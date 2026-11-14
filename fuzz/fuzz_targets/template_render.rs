//! Coverage-guided fuzzing of the chat-template renderer (spec S03-R007/R011): arbitrary template text must compile or
//! return a typed error, and wherever it renders, the output must stay bounded (the render caps and value budgets are
//! exactly what this target exercises). The context is the kind of data a server passes: messages, tools, strings,
//! numbers and a namespace-shaped object.
#![no_main]

use libfuzzer_sys::fuzz_target;
use serde_json::json;
use strata_template::ChatTemplate;

fuzz_target!(|data: &[u8]| {
    // a fuzz iteration should stay cheap; a real template is far below this
    if data.len() > 1 << 16 {
        return;
    }
    let Ok(source) = std::str::from_utf8(data) else {
        return;
    };
    let Ok(tmpl) = ChatTemplate::new(source) else {
        return;
    };
    let ctx = json!({
        "messages": [
            {"role": "system", "content": "s"},
            {"role": "user", "content": "hello <|endoftext|> \u{1c}"},
            {"role": "assistant", "content": null, "reasoning_content": "r"},
        ],
        "tools": [{"name": "t", "description": "d", "parameters": {"type": "object"}}],
        "add_generation_prompt": true,
        "bos_token": "<s>",
        "eos_token": "</s>",
        "x": [1, 2.5, null, true, "s"],
    });
    let _ = tmpl.render(&ctx);
});
