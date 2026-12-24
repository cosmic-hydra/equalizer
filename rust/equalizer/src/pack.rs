//! The Equalizer extension pack.
//!
//! Equalizer's SoTA surface is not a reimplementation of the agent — the CLI
//! is closed source and keeps improving on its own. It is the CLI's documented
//! extension points: repository skills under `.agents/skills/` that the CLI
//! loads into every session in the folder, and standing rules in `AGENTS.md`.
//!
//! The pack is embedded in the binary from `pack/` at the repository root, so
//! `equalizer init` works offline and always writes what this version was
//! tested with. The Equalizer repository itself is initialized from the same
//! files: the dogfood check is `diff -r pack/skills .agents/skills`, which
//! must be empty; the `AGENTS.md` section is merged between markers in the
//! repository root's `AGENTS.md`, not copied under `.agents/`.

use std::fs;
use std::path::{Path, PathBuf};

/// The skill that teaches the task loop. Named `equalizer-swe` on disk.
pub const SKILL_SWE_NAME: &str = "equalizer-swe";
pub const SKILL_SWE: &str = include_str!("../../../pack/skills/equalizer-swe/SKILL.md");
pub const SKILL_VERIFY: &str = include_str!("../../../pack/skills/equalizer-verify/SKILL.md");
/// An `AGENTS.md` section bounded by markers, so `init` stays idempotent.
pub const AGENTS_SECTION: &str = include_str!("../../../pack/AGENTS.md");

const MARK_BEGIN: &str = "<!-- equalizer:begin -->";
const MARK_END: &str = "<!-- equalizer:end -->";

#[derive(Debug)]
pub struct Installed {
    pub skills: Vec<PathBuf>,
    pub agents: PathBuf,
    /// True when `AGENTS.md` was created rather than merged into.
    pub agents_created: bool,
}

fn skill_dir(workdir: &Path, name: &str) -> PathBuf {
    workdir.join(".agents").join("skills").join(name)
}

/// The file whose presence means "this repo carries the pack".
pub fn swe_path(workdir: &Path) -> PathBuf {
    skill_dir(workdir, SKILL_SWE_NAME).join("SKILL.md")
}

/// True when both skills are in place, which is what `run` keys on.
pub fn has_pack(workdir: &Path) -> bool {
    swe_path(workdir).is_file() && skill_dir(workdir, "equalizer-verify").join("SKILL.md").is_file()
}

/// Idempotently merge the Equalizer section into `AGENTS.md`.
///
/// With markers present the section is replaced in place, so a human's other
/// rules survive and stay in their order. Without them the section is appended.
fn merge_agents(path: &Path) -> Result<bool, String> {
    let existing = fs::read_to_string(path).unwrap_or_default();
    let section = AGENTS_SECTION.trim_end();
    let new_text = if existing.contains(MARK_BEGIN) && existing.contains(MARK_END) {
        let start = existing.find(MARK_BEGIN).expect("checked above");
        let end = existing.find(MARK_END).expect("checked above") + MARK_END.len();
        format!("{}{}{}", &existing[..start], section, &existing[end..])
    } else if existing.trim().is_empty() {
        format!("{}\n", section)
    } else {
        // Separate from whatever is there; a heading boundary is enough.
        if existing.ends_with('\n') {
            format!("{existing}\n{section}\n")
        } else {
            format!("{existing}\n\n{section}\n")
        }
    };
    let created = !path.exists();
    fs::write(path, new_text).map_err(|e| format!("could not write {}: {e}", path.display()))?;
    Ok(created)
}

/// Install the pack into `workdir`. Refuses to clobber without `force`.
pub fn install(workdir: &Path, force: bool) -> Result<Installed, String> {
    let swe = swe_path(workdir);
    let verify = skill_dir(workdir, "equalizer-verify").join("SKILL.md");

    if !force && (swe.exists() || verify.exists()) {
        return Err(format!(
            "the pack is already installed in {} — pass --force to overwrite",
            workdir.join(".agents").join("skills").display()
        ));
    }

    for (path, contents) in [(&swe, SKILL_SWE), (&verify, SKILL_VERIFY)] {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("could not create {}: {e}", parent.display()))?;
        }
        fs::write(path, contents)
            .map_err(|e| format!("could not write {}: {e}", path.display()))?;
    }

    let agents = workdir.join("AGENTS.md");
    let agents_created = merge_agents(&agents)?;

    Ok(Installed {
        skills: vec![swe, verify],
        agents,
        agents_created,
    })
}

/// The first line of a failing log that looks like the actual error. Later
/// lines are usually fallout; the model's job starts at the cause.
pub fn first_error_line(output: &str) -> Option<&str> {
    output.lines().find(|line| {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            return false;
        }
        let low = trimmed.to_lowercase();
        low.contains("error") || low.contains("failed") || low.contains("panic")
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("equalizer-pack-{tag}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn install_writes_both_skills_and_agents() {
        let dir = temp("install");
        let installed = install(&dir, false).unwrap();
        assert_eq!(installed.skills.len(), 2);
        assert!(has_pack(&dir));
        assert_eq!(
            fs::read_to_string(swe_path(&dir)).unwrap(),
            SKILL_SWE,
            "what lands on disk must be exactly what is embedded"
        );
        assert!(installed.agents.exists());
        assert!(fs::read_to_string(&dir.join("AGENTS.md")).unwrap().contains("Equalizer"));
    }

    #[test]
    fn second_install_is_refused_until_forced() {
        let dir = temp("refuse");
        install(&dir, false).unwrap();
        let err = install(&dir, false).unwrap_err();
        assert!(err.contains("--force"), "{err}");
        install(&dir, true).unwrap();
    }

    #[test]
    fn agents_merge_keeps_human_rules_and_stays_idempotent() {
        let dir = temp("merge");
        let agents = dir.join("AGENTS.md");
        fs::write(&agents, "# House rules\n\nBe kind to reviewers.\n").unwrap();
        install(&dir, false).unwrap();
        let text = fs::read_to_string(&agents).unwrap();
        assert!(text.contains("House rules"));
        assert!(text.contains("Equalizer"));
        assert!(text.find("House rules").unwrap() < text.find(MARK_BEGIN).unwrap());

        // Re-running replaces the section rather than growing the file.
        let before = text.clone();
        install(&dir, true).unwrap();
        let after = fs::read_to_string(&agents).unwrap();
        assert_eq!(before, after, "init must be idempotent");
        assert_eq!(after.matches(MARK_BEGIN).count(), 1);
    }

    #[test]
    fn skill_names_in_frontmatter_match_folder_names() {
        // The CLI reads `name` from the frontmatter; a mismatch would make
        // `--skill equalizer-swe` address a skill that is not there.
        for (contents, folder) in [(SKILL_SWE, "equalizer-swe"), (SKILL_VERIFY, "equalizer-verify")] {
            assert!(contents.starts_with("---\n"), "{folder} needs frontmatter");
            let name_line = contents
                .lines()
                .find(|l| l.starts_with("name:"))
                .unwrap_or_else(|| panic!("{folder} needs a name"));
            assert_eq!(name_line, format!("name: {folder}"));
            let has_description = contents.lines().any(|l| l.starts_with("description:"));
            assert!(has_description, "{folder} needs a description");
        }
    }

    #[test]
    fn first_error_line_finds_the_cause_not_the_fallout() {
        let log = "   Compiling demo\nwarning: unused variable\nerror[E0308]: mismatched types\n  --> src/main.rs:9:23\nnote: expected `i32`";
        assert_eq!(first_error_line(log).unwrap().trim(), "error[E0308]: mismatched types");
        assert_eq!(first_error_line("FAILED test_add\nassertions: 2 run, 1 failed").unwrap().trim(), "FAILED test_add");
        assert_eq!(first_error_line("all good").is_none(), true);
    }
}
