//! The system prompt (`instructions`) for a run.
//!
//! Three layers, composed in this order: the harness's own discipline, the
//! repository's standing rules from `AGENTS.md`, and the loaded skills from
//! `.agents/skills/<name>/SKILL.md`. The Agent API replaces any effort
//! level's prompt with this field, so what lands here is the whole standing
//! context — kept lean, because every token is re-processed each step.

use crate::pack;
use std::path::Path;

/// Which skills a run loads. The default is the pack's task loop, whenever the
/// pack is installed; `--skill` overrides, and a run without the pack loads
/// none — the harness discipline still applies.
pub fn default_skills(workdir: &Path) -> Vec<String> {
    if pack::has_pack(workdir) {
        vec![pack::SKILL_SWE_NAME.to_string()]
    } else {
        Vec::new()
    }
}

/// Read a skill's body: YAML frontmatter stripped, body kept verbatim.
fn skill_body(path: &Path) -> Option<String> {
    let text = std::fs::read_to_string(path).ok()?;
    let body = if let Some(rest) = text.strip_prefix("---\n") {
        rest.split_once("\n---")
            .map(|(_, after)| after.trim_start_matches('\n').to_string())
            .unwrap_or_else(|| text.clone())
    } else {
        text
    };
    let body = body.trim();
    if body.is_empty() {
        None
    } else {
        Some(body.to_string())
    }
}

/// Load the named skills from the pack directory.
pub fn skills_text(workdir: &Path, names: &[String]) -> String {
    let mut out = String::new();
    for name in names {
        if name.trim().is_empty() {
            continue;
        }
        let path = workdir
            .join(".agents")
            .join("skills")
            .join(name)
            .join("SKILL.md");
        match skill_body(&path) {
            Some(body) => {
                out.push_str(&format!("\n## Skill: {name}\n\n{body}\n"));
            }
            None => {
                out.push_str(&format!(
                    "\n## Skill: {name}\n\n(not found under .agents/skills/; carry on without it)\n"
                ));
            }
        }
    }
    out
}

fn agents_rules(workdir: &Path) -> String {
    std::fs::read_to_string(workdir.join("AGENTS.md"))
        .ok()
        .map(|t| format!("\n## Repository rules (AGENTS.md)\n\n{}\n", t.trim()))
        .unwrap_or_default()
}

/// Compose the whole system prompt.
pub fn instructions(workdir: &Path, skills: &[String]) -> String {
    let mut text = String::from(
        "You are Equalizer's software-engineering agent, working in one \
repository checkout on the operator's machine.\n\
\n\
You have four tools, all executed locally in the working folder: bash \
(run any shell command), read_file, write_file, edit_file. Read before \
editing; prefer the smallest change that fixes the cause.\n\
\n\
Discipline:\n\
- Understand the task and the repository before changing anything.\n\
- Reproduce a failure before claiming to fix it.\n\
- Before claiming work done, run the repository's check yourself and report \
its output. An unverifiable claim is a failure.\n\
- Never edit a test, a check, or CI configuration to make it pass.\n\
- Say what you did not check.\n",
    );
    text.push_str(&agents_rules(workdir));
    text.push_str(&skills_text(workdir, skills));
    text
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(tag: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("equalizer-prompt-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn instructions_carry_the_discipline() {
        let dir = scratch("bare");
        let text = instructions(&dir, &[]);
        assert!(text.contains("bash"));
        assert!(text.contains("Never edit a test"));
        assert!(text.contains("Say what you did not check"));
        assert!(!text.contains("Skill:"), "no skills requested, none loaded");
    }

    #[test]
    fn agents_rules_are_included_when_present() {
        let dir = scratch("rules");
        std::fs::write(dir.join("AGENTS.md"), "Always run `make check`.").unwrap();
        let text = instructions(&dir, &[]);
        assert!(text.contains("Always run `make check`."), "{text}");
    }

    #[test]
    fn skills_are_loaded_without_frontmatter() {
        let dir = scratch("skills");
        let skill_dir = dir.join(".agents").join("skills").join("demo").join("SKILL.md");
        std::fs::create_dir_all(skill_dir.parent().unwrap()).unwrap();
        std::fs::write(
            &skill_dir,
            "---\nname: demo\ndescription: test skill\n---\n\nBe terse.",
        )
        .unwrap();
        let text = instructions(&dir, &["demo".to_string()]);
        assert!(text.contains("## Skill: demo"), "{text}");
        assert!(text.contains("Be terse."));
        assert!(!text.contains("description: test skill"), "frontmatter must not leak");
    }

    #[test]
    fn a_missing_skill_is_said_not_hidden() {
        let dir = scratch("missing");
        let text = instructions(&dir, &["ghost".to_string()]);
        assert!(text.contains("(not found under .agents/skills/"), "{text}");
    }

    #[test]
    fn default_skills_follow_the_pack() {
        let dir = scratch("default");
        assert!(default_skills(&dir).is_empty());
        std::fs::create_dir_all(dir.join(".agents").join("skills").join("equalizer-swe")).unwrap();
        std::fs::write(
            dir.join(".agents").join("skills").join("equalizer-swe").join("SKILL.md"),
            "body",
        )
        .unwrap();
        std::fs::create_dir_all(dir.join(".agents").join("skills").join("equalizer-verify")).unwrap();
        std::fs::write(
            dir.join(".agents").join("skills").join("equalizer-verify").join("SKILL.md"),
            "body",
        )
        .unwrap();
        assert_eq!(default_skills(&dir), vec!["equalizer-swe".to_string()]);
    }
}
