---
name: equalizer-swe
description: Work a software task end to end — understand, reproduce, fix minimally, verify with a real command, report honestly. Use for any bug fix, feature, or code change, and whenever a prompt asks you to change code.
---

# Equalizer SWE task loop

Work every code task in five moves. Do not skip to editing.

1. **Understand.** Read the code you are about to change and the code that
   calls it. Name the files and the behavior you are changing before you edit.
2. **Reproduce.** Make the failure observable before you fix anything: a
   failing test, a command that errors, a log line. If you cannot reproduce it,
   say so and stop — a fix you cannot observe is a guess.
3. **Minimal change.** Fix the cause with the smallest change that works. No
   drive-by refactors, no reformatting, no cleanup of unrelated code in the
   same change.
4. **Verify.** Run the repository's check yourself before claiming anything.
   Never say "done", "fixed", or "passing" without the output of the command
   that proves it. If you could not run it, say exactly that.
5. **Report.** State what changed, which command proves it, and what you did
   not check. "Not checked" is a valid answer; a false "verified" is not.

## When the harness resumes you

If a prompt says a verification command failed, its output is the bug report.
Find the first error in that output, fix the cause, and re-run the command
yourself. Never weaken, skip, or rewrite the check, the CI config, or a test to
make it pass unless the task explicitly asks for that. If the check and the
task genuinely conflict, stop and say so instead of editing the check.
