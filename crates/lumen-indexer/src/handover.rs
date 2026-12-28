use hmac::{Hmac, KeyInit, Mac};
use lumen_core::{HandoverAuthMode, HandoverConfig, HandoverSinkMode};
use lumen_ml_api::MlError;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::time::{SystemTime, UNIX_EPOCH};

type HmacSha256 = Hmac<Sha256>;

pub const HPKG_MAGIC: &[u8; 4] = b"HPKG";
pub const HPKG_VERSION: u16 = 1;
pub const HPKG_MAX_CHUNK_BYTES: usize = 48 * 1024 * 1024; // Fits comfortably under Cloudflare 100 MB cap

pub const HEADER_TS: &str = "X-Handover-Ts";
pub const HEADER_NONCE: &str = "X-Handover-Nonce";
pub const HEADER_SIGNATURE: &str = "X-Handover-Signature";

#[derive(Debug, Clone, Serialize)]
pub struct WireItem {
    pub id: String,
    pub kind: String,
    pub mime: String,
    pub payload: Vec<u8>,
    pub timestamp: Option<i64>,
    pub source_revision: Option<String>,
    pub frame_offsets: Option<Vec<u64>>,
    pub dim: Option<usize>,
}

#[derive(Debug, Serialize)]
struct ManifestEntry {
    id: String,
    kind: String,
    mime: String,
    offset: usize,
    length: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    timestamp: Option<i64>,
    #[serde(rename = "sourceRevision", skip_serializing_if = "Option::is_none")]
    source_revision: Option<String>,
    #[serde(rename = "frameCount", skip_serializing_if = "Option::is_none")]
    frame_count: Option<usize>,
    #[serde(rename = "frameOffsets", skip_serializing_if = "Option::is_none")]
    frame_offsets: Option<Vec<u64>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    dim: Option<usize>,
}

#[derive(Debug, Serialize)]
struct EnvelopeManifest<'a> {
    #[serde(skip_serializing_if = "Option::is_none")]
    engine: Option<&'a str>,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    client: BTreeMap<String, String>,
    sink: &'a str,
    items: Vec<ManifestEntry>,
}

pub fn sink_as_str(mode: HandoverSinkMode) -> &'static str {
    match mode {
        HandoverSinkMode::Local => "local",
        HandoverSinkMode::Server => "server",
        HandoverSinkMode::Both => "both",
    }
}

/// Encodes a batch of prepared media/embedding items into the byte-exact ReFra Handover `HPKG` envelope:
/// `magic("HPKG") | u16 LE version(1) | u16 LE flags(0) | u32 LE manifest_len | JSON manifest | payload`.
pub fn encode_hpkg_envelope(
    items: &[WireItem],
    engine: Option<&str>,
    sink: &str,
    client: BTreeMap<String, String>,
) -> Result<Vec<u8>, MlError> {
    let mut entries = Vec::with_capacity(items.len());
    let mut payload_len = 0usize;
    for item in items {
        entries.push(ManifestEntry {
            id: item.id.clone(),
            kind: item.kind.clone(),
            mime: item.mime.clone(),
            offset: payload_len,
            length: item.payload.len(),
            timestamp: item.timestamp,
            source_revision: item.source_revision.clone(),
            frame_count: item.frame_offsets.as_ref().map(|o| o.len()),
            frame_offsets: item.frame_offsets.clone(),
            dim: item.dim,
        });
        payload_len += item.payload.len();
    }

    let manifest = EnvelopeManifest {
        engine,
        client,
        sink,
        items: entries,
    };
    let manifest_bytes =
        serde_json::to_vec(&manifest).map_err(|e| MlError::Runtime(e.to_string()))?;

    let mut out = Vec::with_capacity(12 + manifest_bytes.len() + payload_len);
    out.extend_from_slice(HPKG_MAGIC);
    out.extend_from_slice(&HPKG_VERSION.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&(manifest_bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(&manifest_bytes);
    for item in items {
        out.extend_from_slice(&item.payload);
    }
    Ok(out)
}

/// Splits items into chunks each safely under `max_bytes` (default 48 MB).
pub fn chunk_wire_items<'a>(items: &'a [WireItem], max_bytes: usize) -> Vec<&'a [WireItem]> {
    let mut chunks = Vec::new();
    let mut start = 0usize;
    let mut acc = 0usize;
    for (i, item) in items.iter().enumerate() {
        let sz = item.payload.len() + 256;
        if i > start && acc + sz > max_bytes {
            chunks.push(&items[start..i]);
            start = i;
            acc = 0;
        }
        acc += sz;
    }
    if start < items.len() {
        chunks.push(&items[start..]);
    }
    chunks
}

/// Computes `hex(HMAC_SHA256(secret, "$ts\n$nonce\n$METHOD\n$target\n$sha256hex(body)"))`.
pub fn hmac_signature(
    secret: &str,
    ts_seconds: &str,
    nonce: &str,
    method: &str,
    target: &str,
    body: &[u8],
) -> String {
    let body_hash = hex::encode(Sha256::digest(body));
    let message = format!("{ts_seconds}\n{nonce}\n{method}\n{target}\n{body_hash}");
    let mut mac =
        HmacSha256::new_from_slice(secret.as_bytes()).expect("HMAC accepts any key length");
    mac.update(message.as_bytes());
    hex::encode(mac.finalize().into_bytes())
}

#[derive(Debug, Clone, Deserialize)]
pub struct HandoverHealth {
    pub status: Option<String>,
    #[serde(default)]
    pub engines: Vec<String>,
}

/// HTTP client supporting both Bearer and HMAC request signing against a ReFra Handover server.
pub struct HandoverClient {
    config: HandoverConfig,
    http: reqwest::blocking::Client,
}

impl HandoverClient {
    pub fn new(config: HandoverConfig) -> Result<Self, MlError> {
        let _ = rustls::crypto::aws_lc_rs::default_provider().install_default();
        let roots: Vec<reqwest::Certificate> = webpki_root_certs::TLS_SERVER_ROOT_CERTS
            .iter()
            .filter_map(|c| reqwest::Certificate::from_der(c.as_ref()).ok())
            .collect();
        let http = reqwest::blocking::Client::builder()
            .user_agent(concat!("lumen/", env!("CARGO_PKG_VERSION")))
            .connect_timeout(std::time::Duration::from_secs(15))
            .timeout(std::time::Duration::from_secs(120))
            .tls_certs_only(roots)
            .build()
            .map_err(|e| MlError::Runtime(e.to_string()))?;
        Ok(Self { config, http })
    }

    pub fn base_url(&self) -> &str {
        self.config
            .local_url
            .as_deref()
            .filter(|s| !s.is_empty())
            .unwrap_or(&self.config.server_url)
            .trim_end_matches('/')
    }

    pub fn is_plain_http(&self) -> bool {
        self.base_url().starts_with("http://")
    }

    fn apply_auth(
        &self,
        req: reqwest::blocking::RequestBuilder,
        method: &str,
        target: &str,
        body: &[u8],
    ) -> reqwest::blocking::RequestBuilder {
        match self.config.auth_mode {
            HandoverAuthMode::Bearer => req.bearer_auth(&self.config.access_secret),
            HandoverAuthMode::Hmac => {
                let ts = SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .map(|d| d.as_secs().to_string())
                    .unwrap_or_else(|_| "0".into());
                let nonce = hex::encode(uuid::Uuid::new_v4().as_bytes());
                let sig = hmac_signature(&self.config.access_secret, &ts, &nonce, method, target, body);
                req.header(HEADER_TS, ts)
                    .header(HEADER_NONCE, nonce)
                    .header(HEADER_SIGNATURE, sig)
            }
        }
    }

    /// Probes `/health` to verify connectivity, auth secret, and advertised engines.
    pub fn test_connection(&self) -> Result<HandoverHealth, MlError> {
        let base = self.base_url();
        if !base.starts_with("http://") && !base.starts_with("https://") {
            return Err(MlError::InvalidInput(
                "Handover server URL must start with http:// or https://".into(),
            ));
        }
        let target = "/health";
        let url = format!("{base}{target}");
        let req = self.apply_auth(self.http.get(&url), "GET", target, &[]);
        let resp = req.send().map_err(|e| MlError::Runtime(format!("{url}: {e}")))?;
        if !resp.status().is_success() {
            return Err(MlError::Runtime(format!(
                "Handover returned HTTP {} for {url}",
                resp.status()
            )));
        }
        let body = resp
            .bytes()
            .map_err(|e| MlError::Runtime(format!("failed reading Handover health body: {e}")))?;
        serde_json::from_slice::<HandoverHealth>(&body)
            .map_err(|e| MlError::Runtime(format!("invalid Handover health JSON: {e}")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn handover_client_tls_builder_initializes() {
        let client = HandoverClient::new(HandoverConfig::default()).unwrap();
        assert!(client.base_url().is_empty() || client.base_url().starts_with("http"));
    }

    // Frozen golden output from `reference/ReFra-6.0.0/.../HandoverWireTest.kt`.
    const GOLDEN_ENVELOPE_HEX: &str = concat!(
        "48504b47010000005d0100007b22656e67696e65223a226567322d7134222c",
        "22636c69656e74223a7b22617070223a2272656672612d67616c6c657279227d",
        "2c2273696e6b223a22626f7468222c226974656d73223a5b7b226964223a22",
        "3432222c226b696e64223a22696d616765222c226d696d65223a22696d616765",
        "2f6a706567222c226f6666736574223a302c226c656e677468223a31302c22",
        "74696d657374616d70223a313733353638393630302c22736f757263655265",
        "766973696f6e223a227265762d61227d2c7b226964223a223433222c226b69",
        "6e64223a22766964656f222c226d696d65223a22696d6167652f6a70656722",
        "2c226f6666736574223a31302c226c656e677468223a31342c2274696d6573",
        "74616d70223a313733353638393730302c22736f757263655265766973696f",
        "6e223a227265762d62222c226672616d65436f756e74223a322c226672616d",
        "654f666673657473223a5b302c375d7d5d7dffd84a50454744415441667261",
        "6d6541416672616d654242"
    );

    #[test]
    fn handover_wire_suite_matches_golden_bytes() {
        let mut p1 = vec![0xFFu8, 0xD8u8];
        p1.extend_from_slice(b"JPEGDATA");
        let items = vec![
            WireItem {
                id: "42".into(),
                kind: "image".into(),
                mime: "image/jpeg".into(),
                payload: p1,
                timestamp: Some(1_735_689_600),
                source_revision: Some("rev-a".into()),
                frame_offsets: None,
                dim: None,
            },
            WireItem {
                id: "43".into(),
                kind: "video".into(),
                mime: "image/jpeg".into(),
                payload: b"frameAAframeBB".to_vec(),
                timestamp: Some(1_735_689_700),
                source_revision: Some("rev-b".into()),
                frame_offsets: Some(vec![0, 7]),
                dim: None,
            },
        ];
        let mut client = BTreeMap::new();
        client.insert("app".into(), "refra-gallery".into());

        let actual = encode_hpkg_envelope(&items, Some("eg2-q4"), "both", client).unwrap();
        let expected = hex::decode(GOLDEN_ENVELOPE_HEX).unwrap();
        assert_eq!(actual, expected);

        // Verify deterministic HMAC signature computation.
        let sig1 = hmac_signature("secret", "1700000000", "abc", "POST", "/jobs?x=1", &actual);
        let sig2 = hmac_signature("secret", "1700000000", "abc", "POST", "/jobs?x=1", &actual);
        assert_eq!(sig1, sig2);
        assert_eq!(sig1.len(), 64);

        // Verify chunking respects max byte ceiling.
        let chunks = chunk_wire_items(&items, 300);
        assert_eq!(chunks.len(), 2);
    }
}
