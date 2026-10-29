//! S10-R008/R009: the prompt-cache turn marker and the end-of-turn token, derived from the chat template (synthetic
//! templates and vocabularies, CI-runnable).
#![allow(missing_docs)]

use strata_server::cpu::template_turn_tokens;
use strata_template::ChatTemplate;
use strata_tok::{Tokenizer, byte_to_char};

const CONTROL: i32 = 3;

/// 256 byte tokens, then the given special literals (CONTROL), in order from id 256.
fn tokenizer(specials: &[&str]) -> Tokenizer {
    let mut tokens: Vec<String> = (0..=255u8).map(|b| byte_to_char(b).to_string()).collect();
    let mut types = vec![1; 256];
    for s in specials {
        tokens.push((*s).to_owned());
        types.push(CONTROL);
    }
    Tokenizer::new(tokens, vec![], Some(types), "qwen35").expect("synthetic vocabulary")
}

// covers S10-R008
// covers S10-R009
#[test]
fn chatml_marker_is_im_start_and_turn_end_is_im_end() {
    let tok = tokenizer(&["<|im_start|>", "<|im_end|>"]);
    let t = ChatTemplate::new(
        "{%- for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{%- endfor %}\
         {%- if add_generation_prompt %}<|im_start|>assistant\n{%- endif %}",
    )
    .expect("template");
    let (turn, end) = template_turn_tokens(&tok, &t);
    assert_eq!(turn, tok.token_id("<|im_start|>"));
    assert_eq!(end, tok.token_id("<|im_end|>"));
}

// covers S10-R008
// covers S10-R009
#[test]
fn header_style_template_marks_the_header_closer_and_eot() {
    // llama-3 style: the last special before the user text is the header closer; the turn ends with <|eot_id|>
    let tok = tokenizer(&[
        "<|begin_of_text|>",
        "<|start_header_id|>",
        "<|end_header_id|>",
        "<|eot_id|>",
    ]);
    let t = ChatTemplate::new(
        "{{ '<|begin_of_text|>' }}{%- for m in messages %}<|start_header_id|>{{ m.role }}<|end_header_id|>\n\n{{ m.content }}<|eot_id|>{%- endfor %}",
    )
    .expect("template");
    let (turn, end) = template_turn_tokens(&tok, &t);
    assert_eq!(turn, tok.token_id("<|end_header_id|>"));
    assert_eq!(end, tok.token_id("<|eot_id|>"));
}

// covers S10-R008
#[test]
fn a_template_without_special_tokens_gives_no_marker() {
    let tok = tokenizer(&["<|im_start|>"]);
    let t =
        ChatTemplate::new("{%- for m in messages %}{{ m.role }}: {{ m.content }}\n{%- endfor %}")
            .expect("template");
    assert_eq!(template_turn_tokens(&tok, &t), (None, None));
}

// covers S10-R008
#[test]
fn a_template_that_refuses_the_probe_gives_no_marker() {
    let tok = tokenizer(&["<|im_start|>"]);
    let t = ChatTemplate::new("{{ raise_exception('no probe') }}").expect("template");
    assert_eq!(template_turn_tokens(&tok, &t), (None, None));
}
