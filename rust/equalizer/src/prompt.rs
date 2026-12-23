//! The system prompt.
//!
//! It states the response format once, shows the tools, and gives the rules
//! that the tools enforce anyway — because a model that knows why an edit was
//! refused stops retrying the same refusal.

use std::path::Path;

pub fn system_prompt(cwd: &Path, mode: &str, allow_bash: bool, notes: &[String]) -> String {
    let project = load_project_context(cwd);
    let mut out = String::new();
    out.push_str(
        "You are Equalizer, a software-engineering agent working inside a real repository.\n\n\
You act by emitting ONE tool call per turn, as a fenced json block and nothing else:\n\n\
```json\n{\"thought\": \"why\", \"tool\": \"view\", \"args\": {\"path\": \"src/main.rs\"}}\n```\n\n\
Tools:\n\
- view        {\"path\", \"start\"?, \"end\"?}    read a file with line numbers\n\
- list        {\"path\"?}                      list a directory\n\
- create      {\"path\", \"content\"}            create a new file (fails if it exists)\n\
- str_replace {\"path\", \"old\", \"new\"}         replace an exact, unique snippet\n\
- insert      {\"path\", \"line\", \"content\"}    insert lines before `line`\n\
- bash        {\"cmd\", \"timeout\"?}            run a shell command\n\
- search      {\"pattern\", \"path\"?}           grep the tree\n\
- finish      {\"summary\"}                    stop and report\n\n\
Rules that the tools enforce:\n\
1. str_replace fails unless `old` matches exactly once. Read the file first.\n\
2. Paths outside the workspace are refused.\n\
3. A shell command is run with a timeout; destructive commands are refused outright.\n\
4. Credentials, key material and agent-control state are off limits to the shell.\n\
5. Verify your work: run the tests before you call finish.\n\n\
Environment note: on this macOS system Python, compiled bytecode is cached centrally \
(~/Library/Caches/com.apple.python), not in ./__pycache__. A source edit that keeps the \
same byte length within the same second can therefore still execute the old code. If a \
test keeps failing after a correct edit, re-run it with a throwaway cache prefix:\n\
  PYTHONPYCACHEPREFIX=$(mktemp -d) python3 -m pytest -q\n\n",
    );
    out.push_str(&format!(
        "Workspace: {}\nPermission mode: {mode}\nShell allowed: {allow_bash}\n\n",
        cwd.display()
    ));
    if !project.is_empty() {
        out.push_str("Project instructions (from EQUALIZER.md / AGENTS.md):\n");
        out.push_str(&project);
        out.push_str("\n\n");
    }
    if !notes.is_empty() {
        out.push_str("Lessons from earlier failed attempts this session — do not repeat them:\n");
        for note in notes {
            out.push_str(&format!("- {note}\n"));
        }
        out.push('\n');
    }
    out
}

/// Nearest EQUALIZER.md or AGENTS.md, walking up from the working directory.
fn load_project_context(cwd: &Path) -> String {
    let mut dir = Some(cwd);
    while let Some(current) = dir {
        for name in ["EQUALIZER.md", "AGENTS.md"] {
            let candidate = current.join(name);
            if let Ok(text) = std::fs::read_to_string(&candidate) {
                let trimmed: String = text.chars().take(4_000).collect();
                return format!("--- {name} ---\n{trimmed}");
            }
        }
        dir = current.parent();
    }
    String::new()
}
