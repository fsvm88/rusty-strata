//! S03-R010: template capabilities are found by rendering probe conversations and searching the output.
#![allow(missing_docs)]

use std::sync::Arc;

use axum::body::Body;
use axum::http::Request;
use http_body_util::BodyExt;
use serde_json::Value;
use strata_server::engine::MockEngine;
use strata_server::{ServerConfig, router};
use tower::ServiceExt;

async fn caps(template: &str) -> Value {
    let e = Arc::new(MockEngine::new(&["x"]).with_template(template));
    let a = router(e, ServerConfig::default());
    let res = a
        .oneshot(Request::get("/props").body(Body::empty()).unwrap())
        .await
        .unwrap();
    let v: Value =
        serde_json::from_slice(&res.into_body().collect().await.unwrap().to_bytes()).unwrap();
    v["chat_template_caps"].clone()
}

/// Renders tools, tool calls (with their arguments), tool results, system messages and kept reasoning.
const FULL: &str = "{%- if tools %}{% for t in tools %}[tool {{ t.name }}: {{ t.description }}] <tool_call><function=x> {% endfor %}{% endif -%}\
{%- for m in messages %}<{{ m.role }}>{{ m.content }}\
{%- if m.reasoning_content %}<think>{{ m.reasoning_content }}</think>{% endif %}\
{%- if m.tool_calls %}{% for c in m.tool_calls %}<tool_call>{{ c.function.name }}({{ c.function.arguments.arg }}){% endfor %}{% endif %}\
</{{ m.role }}>{% endfor %}";

// covers S03-R010
#[tokio::test(flavor = "multi_thread")]
async fn capabilities_follow_what_the_template_renders() {
    let all = caps(FULL).await;
    for k in [
        "supports_tools",
        "supports_tool_calls",
        "supports_system_role",
        "supports_parallel_tool_calls",
        "supports_preserve_reasoning",
    ] {
        assert_eq!(all[k], true, "{k}: {all}");
    }
    // a template that ignores tools says so, and cannot do tool calls either
    let plain = caps("{% for m in messages %}<{{ m.role }}>{{ m.content }}{% endfor %}").await;
    assert_eq!(plain["supports_tools"], false);
    assert_eq!(plain["supports_tool_calls"], false);
    assert_eq!(plain["supports_parallel_tool_calls"], false);
    assert_eq!(plain["supports_system_role"], true);
    assert_eq!(plain["supports_preserve_reasoning"], false);
    // one that drops system messages
    let nosys = caps(&FULL.replace(
        "{%- for m in messages %}",
        "{%- for m in messages if m.role != 'system' %}",
    ))
    .await;
    assert_eq!(nosys["supports_system_role"], false);
    assert_eq!(nosys["supports_tools"], true);
    // one that shows only the first tool call of an assistant message: single yes, parallel no
    let single = caps(&FULL.replace(
        "{% for c in m.tool_calls %}",
        "{% for c in m.tool_calls[:1] %}",
    ))
    .await;
    assert_eq!(single["supports_tool_calls"], true);
    assert_eq!(single["supports_parallel_tool_calls"], false);
    // probing is deterministic
    assert_eq!(caps(FULL).await, all);
}
