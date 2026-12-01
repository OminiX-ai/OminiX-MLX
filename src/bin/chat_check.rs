//! `dsv41-chat-check <model_dir> <request.json>`: the prompt a chat request renders to (mlx-serve's DeepSeek V4.1
//! template) and its token count, to compare with an endpoint's `usage.prompt_tokens` for the same request.
use deepseek_v41_mlx::chat::{thinking_of, ChatRequest, Template, Tokens};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let (dir, path) = (&args[1], &args[2]);
    let root: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(path).expect("the request file")).expect("JSON");
    let (thinking, effort) = thinking_of(&root);
    let req = ChatRequest { messages: root["messages"].clone(), tools: root.get("tools").cloned(), thinking, effort };
    let t = Template::new().expect("template");
    let r = t.render(&req).expect("render");
    let tok = Tokens::load(dir).expect("tokenizer");
    let ids = tok.encode(&r.text).expect("encode");
    let stable = tok.encode(&r.stable).expect("encode");
    let prefix_ok = ids.len() >= stable.len() && ids[..stable.len()] == stable[..];
    println!("thinking {thinking}; prompt {} tokens, stable part {} tokens (a prefix of the prompt's ids: {prefix_ok}); eos {}, </think> {:?}", ids.len(), stable.len(), tok.eos, tok.think_end);
    let tail: Vec<String> = ids[ids.len().saturating_sub(4)..].iter().map(|&i| format!("{i}={:?}", tok.tok.id_to_token(i as u32).unwrap_or_default())).collect();
    println!("last tokens: {}", tail.join(" "));
}
