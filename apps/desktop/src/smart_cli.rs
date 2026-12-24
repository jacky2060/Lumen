use anyhow::Result;
use clap::Subcommand;
use lumen_core::{AssetId, LumenConfig};
use lumen_indexer::{ensure_builtin_categories, rescore_categories, SmartScanDag};
use lumen_ml_ort::{open_embedding_engine, ModelManager};
use lumen_store::LumenStore;
use std::path::PathBuf;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

use crate::ml_cli::{EngineArg, EpArg};

#[derive(Debug, Subcommand)]
pub enum PeopleCmd {
    /// List clustered people and face counts.
    List,
    /// Assign a display name to a person cluster.
    Rename { person_id: String, name: String },
    /// Hide (or unhide) a person cluster.
    Hide {
        person_id: String,
        #[arg(long)]
        off: bool,
    },
    /// Merge `src` person into `dst` (persisting INCLUDE assertions).
    Merge { dst: String, src: String },
    /// Delete a person and record face suppression boxes so rescans never re-group them.
    Delete { person_id: String },
    /// Rebuild all person clusters deterministically from stored face embeddings.
    Recluster,
}

#[derive(Debug, Subcommand)]
pub enum CategoriesCmd {
    /// List built-in and custom smart categories.
    List,
    /// Create or update a custom smart category.
    Add {
        name: String,
        terms: String,
        #[arg(long, default_value_t = 0.5)]
        sensitivity: f32,
    },
    /// Update a category's sensitivity slider (0.0..=1.0).
    Sensitivity { name: String, value: f32 },
    /// Delete a category by id or name.
    Delete { name: String },
    /// Exclude an asset from a category permanently ("Remove from category").
    Exclude { name: String, asset_id: i64 },
    /// Re-score all categories instantly over indexed embeddings.
    Score {
        #[arg(long, value_enum)]
        engine: Option<EngineArg>,
        #[arg(long, value_enum)]
        ep: Option<EpArg>,
    },
    /// Show assets assigned to a category.
    Show { name: String },
}

pub fn handle_people(store: &LumenStore, cmd: PeopleCmd) -> Result<()> {
    match cmd {
        PeopleCmd::List => {
            let people = store.list_persons()?;
            if people.is_empty() {
                println!("No people clustered yet.");
            } else {
                for p in people {
                    let name = p.display_name.as_deref().unwrap_or("<unnamed>");
                    let hidden = if p.is_hidden { " [hidden]" } else { "" };
                    println!("{}  ({} faces){}  id={}", name, p.face_count, hidden, p.id);
                }
            }
        }
        PeopleCmd::Rename { person_id, name } => {
            if !store.rename_person(&person_id, Some(&name))? {
                anyhow::bail!("Person '{person_id}' not found");
            }
            println!("Renamed '{person_id}' -> '{name}'");
        }
        PeopleCmd::Hide { person_id, off } => {
            if !store.set_person_hidden(&person_id, !off)? {
                anyhow::bail!("Person '{person_id}' not found");
            }
            println!("Person '{person_id}' hidden={}", !off);
        }
        PeopleCmd::Merge { dst, src } => {
            store.merge_persons(&dst, &src)?;
            println!("Merged '{src}' into '{dst}'");
        }
        PeopleCmd::Delete { person_id } => {
            store.delete_person_with_suppressions(&person_id)?;
            println!("Deleted '{person_id}' and recorded suppression boxes");
        }
        PeopleCmd::Recluster => {
            let dag = SmartScanDag::new(Arc::new(AtomicBool::new(false)));
            let (resolved, fresh, unassigned) = dag.run_face_cluster(store)?;
            println!(
                "Reclustered deterministically: resolved={resolved} fresh={fresh} unassigned={unassigned}"
            );
        }
    }
    Ok(())
}

pub fn handle_categories(
    store: &LumenStore,
    config: &LumenConfig,
    models_dir: PathBuf,
    cmd: CategoriesCmd,
) -> Result<()> {
    ensure_builtin_categories(store)?;
    match cmd {
        CategoriesCmd::List => {
            for c in store.list_categories()? {
                let kind = if c.is_custom { "custom" } else { "builtin" };
                println!(
                    "{:<18} [{:<7}] sens={:.2} count={:<4} terms=\"{}\"",
                    c.name, kind, c.sensitivity, c.asset_count, c.prompt_terms
                );
            }
        }
        CategoriesCmd::Add {
            name,
            terms,
            sensitivity,
        } => {
            let cat = store.upsert_category(None, &name, &terms, sensitivity, true)?;
            println!(
                "Saved custom category '{}' (id={}, sensitivity={:.2})",
                cat.name, cat.id, cat.sensitivity
            );
        }
        CategoriesCmd::Sensitivity { name, value } => {
            if !store.update_category_sensitivity(&name, value)? {
                anyhow::bail!("Category '{name}' not found");
            }
            println!("Updated '{name}' sensitivity={:.2}", value.clamp(0.0, 1.0));
        }
        CategoriesCmd::Delete { name } => {
            if !store.delete_category(&name)? {
                anyhow::bail!("Category '{name}' not found");
            }
            println!("Deleted category '{name}'");
        }
        CategoriesCmd::Exclude { name, asset_id } => {
            store.exclude_asset_from_category(&name, AssetId(asset_id))?;
            println!("Excluded asset #{asset_id} from '{name}'");
        }
        CategoriesCmd::Score { engine, ep } => {
            let kind = engine
                .map(|e| e.into_kind())
                .unwrap_or(config.active_search_engine);
            let pref = ep
                .map(|e| e.into_pref())
                .unwrap_or(config.default_execution_provider);
            let mgr = ModelManager::new(models_dir)?;
            let eng = open_embedding_engine(&mgr, kind, pref, &config.model_ep_overrides, false)?;
            let desc = eng.descriptor();
            let index = store.load_vector_index(&desc.id.0, &desc.revision_tag.0, None)?;
            let summary = rescore_categories(store, eng.as_ref(), &index)?;
            for (cat, count) in summary {
                println!("  {:<18} matched {} asset(s)", cat.name, count);
            }
        }
        CategoriesCmd::Show { name } => {
            let rows = store.list_category_assets(&name)?;
            if rows.is_empty() {
                println!("No assets in category '{name}'.");
            } else {
                for (id, score) in rows {
                    if let Some(a) = store.get_asset(id)? {
                        println!("  {:.4}  #{}  {}", score, a.id, a.path.display());
                    }
                }
            }
        }
    }
    Ok(())
}
