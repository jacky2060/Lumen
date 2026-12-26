use lumen_ml_api::RgbFrame;

/// Bilinear resize of an `RgbFrame` to `(dst_w, dst_h)`.
pub fn resize_bilinear(src: &RgbFrame, dst_w: u32, dst_h: u32) -> RgbFrame {
    if src.width == dst_w && src.height == dst_h {
        return src.clone();
    }
    let sw = src.width.max(1) as f32;
    let sh = src.height.max(1) as f32;
    let dw = dst_w.max(1) as usize;
    let dh = dst_h.max(1) as usize;
    let mut out = vec![0u8; dw * dh * 3];

    let x_scale = sw / dw as f32;
    let y_scale = sh / dh as f32;
    let max_x = (src.width.saturating_sub(1)) as i32;
    let max_y = (src.height.saturating_sub(1)) as i32;
    let stride = src.width as usize * 3;

    for y in 0..dh {
        let sy = ((y as f32 + 0.5) * y_scale - 0.5).max(0.0);
        let y0 = (sy.floor() as i32).clamp(0, max_y) as usize;
        let y1 = (y0 as i32 + 1).clamp(0, max_y) as usize;
        let wy = sy - y0 as f32;
        let row0 = y0 * stride;
        let row1 = y1 * stride;

        for x in 0..dw {
            let sx = ((x as f32 + 0.5) * x_scale - 0.5).max(0.0);
            let x0 = (sx.floor() as i32).clamp(0, max_x) as usize;
            let x1 = (x0 as i32 + 1).clamp(0, max_x) as usize;
            let wx = sx - x0 as f32;

            let i00 = row0 + x0 * 3;
            let i01 = row0 + x1 * 3;
            let i10 = row1 + x0 * 3;
            let i11 = row1 + x1 * 3;
            let dst_i = (y * dw + x) * 3;

            for c in 0..3 {
                let top = src.data[i00 + c] as f32 * (1.0 - wx) + src.data[i01 + c] as f32 * wx;
                let bot = src.data[i10 + c] as f32 * (1.0 - wx) + src.data[i11 + c] as f32 * wx;
                let val = top * (1.0 - wy) + bot * wy;
                out[dst_i + c] = val.round().clamp(0.0, 255.0) as u8;
            }
        }
    }

    RgbFrame {
        width: dw as u32,
        height: dh as u32,
        data: out,
    }
}

/// Resizes shorter edge to `short_edge` (aspect-preserving) then center-crops a `crop_size` square.
pub fn resize_and_center_crop(src: &RgbFrame, short_edge: u32, crop_size: u32) -> RgbFrame {
    let min_side = src.width.min(src.height).max(1) as f32;
    let scale = short_edge as f32 / min_side;
    let rw = (src.width as f32 * scale).round().max(crop_size as f32) as u32;
    let rh = (src.height as f32 * scale).round().max(crop_size as f32) as u32;
    let resized = resize_bilinear(src, rw, rh);

    let x0 = (resized.width.saturating_sub(crop_size)) / 2;
    let y0 = (resized.height.saturating_sub(crop_size)) / 2;
    let c = crop_size as usize;
    let mut out = vec![0u8; c * c * 3];
    let src_stride = resized.width as usize * 3;
    let dst_stride = c * 3;
    for y in 0..c {
        let s_off = (y0 as usize + y) * src_stride + x0 as usize * 3;
        let d_off = y * dst_stride;
        out[d_off..d_off + dst_stride].copy_from_slice(&resized.data[s_off..s_off + dst_stride]);
    }

    RgbFrame {
        width: crop_size,
        height: crop_size,
        data: out,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resize_and_center_crop_handles_1x1_and_extreme_ratios() {
        let tiny = RgbFrame {
            width: 1,
            height: 1,
            data: vec![10, 20, 30],
        };
        let out_tiny = resize_and_center_crop(&tiny, 256, 224);
        assert_eq!((out_tiny.width, out_tiny.height), (224, 224));
        assert_eq!(out_tiny.data.len(), 224 * 224 * 3);

        let wide = RgbFrame {
            width: 400,
            height: 2,
            data: vec![128; 400 * 2 * 3],
        };
        let out_wide = resize_and_center_crop(&wide, 256, 224);
        assert_eq!((out_wide.width, out_wide.height), (224, 224));
    }
}
