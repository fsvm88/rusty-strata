//! The Qwen4-35B-A3B packing (fused `attn_qkv_gate`, `ssm_beta_alpha`, `hc_*_down_inject`; the MTP block as the last block of the main
//! file, S04-R071..R073) runs on the device: the HIP engine loads the packed tiny model and gives the same logits as the CPU engine on
//! the packed file and on the unpacked file with the same weights.
#![allow(missing_docs)]

mod common;
use common::{argmax, skip, with_set};
use strata_engine::model4::Qwen4Exp;
use strata_hip::Hip;
use strata_hip::model4::{HipQwen4, plan_layers};
use strata_testkit as kit;

// covers S11-R013
// covers S04-R072
#[test]
fn the_packed_model_runs_on_the_device_like_the_unpacked_one() {
    if skip() {
        return;
    }
    let prompt = [5u32, 17, 3, 90, 41, 41, 8, 63];
    let plain = kit::tiny_qwen4_bytes(21);
    let packed = kit::tiny_qwen4_packed_bytes(21);
    let reference: Vec<Vec<f32>> = with_set("pk-plain", &plain, |set| {
        let cpu = Qwen4Exp::load(set).unwrap();
        let mut st = cpu.new_state();
        prompt
            .iter()
            .map(|&t| cpu.forward(&mut st, t, None).unwrap())
            .collect()
    });
    with_set("pk-packed", &packed, |set| {
        let cpu = Qwen4Exp::load(set).unwrap();
        assert_eq!(cpu.hp.n_layer, 4, "the MTP block is not a main layer");
        let mask = plan_layers(set, 16, u64::MAX / 2).expect("plan");
        assert_eq!(mask.len(), 4);
        assert!(mask.iter().all(|&b| b));
        let mut model = HipQwen4::load_split(Hip::open().expect("hip"), set, 16, &mask)
            .expect("the device loads the fused tensors");
        let mut st = cpu.new_state();
        for (pos, &tok) in prompt.iter().enumerate() {
            let want = cpu.forward(&mut st, tok, None).unwrap();
            assert_eq!(want, reference[pos], "CPU packed == CPU unpacked at {pos}");
            let got = model.forward(tok).expect("device forward");
            let scale = want.iter().fold(0f32, |a, &b| a.max(b.abs())).max(1e-30);
            let worst = got
                .iter()
                .zip(&want)
                .map(|(g, w)| (g - w).abs() / scale)
                .fold(0f32, f32::max);
            assert!(worst < 1e-3, "position {pos}: worst relative {worst:e}");
            assert_eq!(argmax(&got), argmax(&want), "top-1 at {pos}");
        }
    });
}
