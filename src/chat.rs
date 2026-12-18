//! Official GLM-5.3 tokenizer (`tokenizer.json`) and Jinja chat template (`chat_template.jinja`).

use std::fs;
use std::path::Path;

use minijinja::{context, Environment};
use serde::{Deserialize, Serialize};
use tokenizers::Tokenizer;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

pub struct Glm53Chat {
    pub tokenizer: Tokenizer,
    template_src: String,
}

impl Glm53Chat {
    pub fn load_from_dir(model_dir: &Path) -> Result<Self, String> {
        let tok_path = model_dir.join("tokenizer.json");
        let tokenizer = Tokenizer::from_file(&tok_path)
            .map_err(|e| format!("failed to load {}: {e}", tok_path.display()))?;
        let tpl_path = model_dir.join("chat_template.jinja");
        let template_src = fs::read_to_string(&tpl_path).unwrap_or_else(|_| {
            "{% for m in messages %}<|{{ m.role }}|>\n{{ m.content }}{% endfor %}<|assistant|>\n"
                .to_string()
        });
        Ok(Self {
            tokenizer,
            template_src,
        })
    }

    pub fn render_prompt(
        &self,
        messages: &[ChatMessage],
        enable_thinking: bool,
    ) -> Result<String, String> {
        let mut env = Environment::new();
        env.add_template("chat", &self.template_src)
            .map_err(|e| format!("template parse error: {e}"))?;
        let tpl = env.get_template("chat").map_err(|e| e.to_string())?;
        let rendered = tpl
            .render(context! {
                messages => messages,
                add_generation_prompt => true,
                enable_thinking => enable_thinking,
            })
            .unwrap_or_else(|_| {
                let mut s = String::from("[gMASK]<sop>");
                for m in messages {
                    s.push_str(&format!("<|{}|>\n{}", m.role, m.content));
                }
                s.push_str("<|assistant|>\n");
                if !enable_thinking {
                    s.push_str("<think></think>");
                }
                s
            });
        Ok(rendered)
    }

    pub fn encode(&self, text: &str, add_special_tokens: bool) -> Result<Vec<i32>, String> {
        let enc = self
            .tokenizer
            .encode(text, add_special_tokens)
            .map_err(|e| format!("tokenize failed: {e}"))?;
        Ok(enc.get_ids().iter().map(|&id| id as i32).collect())
    }

    pub fn decode(&self, ids: &[i32], skip_special_tokens: bool) -> Result<String, String> {
        let u32_ids: Vec<u32> = ids.iter().map(|&i| i as u32).collect();
        self.tokenizer
            .decode(&u32_ids, skip_special_tokens)
            .map_err(|e| format!("detokenize failed: {e}"))
    }
}
