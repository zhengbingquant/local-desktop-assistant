use ignore::gitignore::Gitignore;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::ffi::CString;
use std::fs::{self, File, OpenOptions};
use std::io::{ErrorKind, Read, Write};
use std::os::fd::OwnedFd;
use std::os::unix::{ffi::OsStrExt, net::UnixStream, process::CommandExt};
use std::path::{Component, Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard};
use std::time::{Duration, Instant};

const OUTPUT_BYTES: usize = 6000;
const FILE_BYTES: usize = 4 * 1024 * 1024;
const SEARCH_BYTES: usize = 32 * 1024 * 1024;
const WALK_ENTRIES: usize = 20_000;
pub const COMMAND_INTERRUPTED: &str = "Command interrupted by user";
static TEMP_ID: AtomicU64 = AtomicU64::new(0);

fn schema(name: &str, description: &str, properties: Value, required: &[&str]) -> Value {
    json!({"type":"function","function":{"name":name,"description":description,
        "parameters":{"type":"object","properties":properties,"required":required,"additionalProperties":false}}})
}

pub fn definitions() -> Value {
    let string = json!({"type":"string"});
    let path = json!({"type":"string","description":"Workspace-relative path"});
    json!([
        schema(
            "list_files",
            "List workspace entries. Defaults to the current directory and depth 2.",
            json!({"path":path, "depth":{"type":"integer","minimum":1,"maximum":8}}),
            &[]
        ),
        schema(
            "search_files",
            "Find literal text in workspace UTF-8 files (skips .gitignore matches, secrets, and binary files). Returns path, line and excerpt.",
            json!({"query":string,"path":path,"case_insensitive":{"type":"boolean"}}),
            &["query"]
        ),
        schema(
            "read_file",
            "Read a UTF-8 file with numbered lines. start_line is 1-based and defaults to 1.",
            json!({"path":path,"start_line":{"type":"integer","minimum":1},"max_lines":{"type":"integer","minimum":1,"maximum":200}}),
            &["path"]
        ),
        schema(
            "write_file",
            "Create a new UTF-8 file and any missing directories after approval. Use edit_file to change an existing file.",
            json!({"path":path,"content":string}),
            &["path", "content"]
        ),
        schema(
            "edit_file",
            "Replace exactly one occurrence of old_text in a UTF-8 file after approval. Include enough surrounding text to identify the occurrence.",
            json!({"path":path,"old_text":string,"new_text":string}),
            &["path", "old_text", "new_text"]
        ),
        schema(
            "run_command",
            "Run a foreground program after approval. Supply argv as separate strings, including the executable first. No shell expansion. cwd defaults to the workspace root.",
            json!({"argv":{"type":"array","items":{"type":"string"},"minItems":1},"cwd":path,"timeout_seconds":{"type":"integer","minimum":1,"maximum":300}}),
            &["argv"]
        )
    ])
}

fn reason(err: std::io::Error) -> String {
    err.to_string()
}

fn required<'a>(args: &'a Value, field: &str) -> Result<&'a str, String> {
    args.get(field)
        .and_then(Value::as_str)
        .ok_or_else(|| format!("Expected a string in {field}"))
}

fn optional_path<'a>(args: &'a Value, field: &str) -> Result<&'a str, String> {
    match args.get(field) {
        Some(_) => required(args, field),
        None => Ok("."),
    }
}

fn number(args: &Value, field: &str, default: usize, max: usize) -> Result<usize, String> {
    match args.get(field) {
        None => Ok(default),
        Some(value) => value
            .as_u64()
            .and_then(|n| usize::try_from(n).ok())
            .filter(|&n| (1..=max).contains(&n))
            .ok_or_else(|| format!("{field} must be an integer between 1 and {max}")),
    }
}

// Resolve existing symlinks component by component, also for paths with missing parents.
pub(crate) fn resolve(root: &Path, raw: &str) -> Result<PathBuf, String> {
    resolve_with_ignore(root, raw, &crate::policy::load_root_gitignore(root).map_err(|e| e.to_string())?)
}

pub(crate) fn resolve_with_ignore(
    root: &Path,
    raw: &str,
    ignore: &Gitignore,
) -> Result<PathBuf, String> {
    if raw.is_empty() {
        return Err("Path cannot be empty".into());
    }
    let mut path = root.to_path_buf();
    let mut requested = root.to_path_buf();
    let mut parts = Path::new(raw).components().peekable();
    while let Some(part) = parts.next() {
        let name = match part {
            Component::CurDir => continue,
            Component::Normal(name) => name,
            _ => return Err("Use a workspace-relative path without '..'".into()),
        };
        requested.push(name);
        path.push(name);
        let meta = match fs::symlink_metadata(&path) {
            Ok(meta) => Some(meta),
            Err(err) if err.kind() == ErrorKind::NotFound => None,
            Err(err) => return Err(reason(err)),
        };
        let is_link = meta.as_ref().is_some_and(|m| m.is_symlink());
        let is_dir = parts.peek().is_some() || if is_link {
            path.is_dir()
        } else {
            meta.as_ref().is_some_and(|m| m.is_dir())
        };
        if crate::policy::is_excluded_path_component(&name.to_string_lossy())
            || ignore.matched(&requested, is_dir).is_ignore()
            || (path != requested && ignore.matched(&path, is_dir).is_ignore())
        {
            return Err("Access to ignored, binary, or sensitive paths is blocked".into());
        }
        if is_link {
            path = fs::canonicalize(&path).map_err(reason)?;
            let relative = path
                .strip_prefix(root)
                .map_err(|_| "Path leaves the workspace")?;
            let mut target = root.to_path_buf();
            for name in relative {
                target.push(name);
                if crate::policy::is_excluded_path_component(&name.to_string_lossy())
                    || ignore.matched(&target, target != path || is_dir).is_ignore()
                {
                    return Err("Symlink points to an ignored, binary, or sensitive path".into());
                }
            }
        }
    }
    Ok(path)
}

fn display_path<'a>(root: &'a Path, path: &'a Path) -> std::borrow::Cow<'a, str> {
    path.strip_prefix(root).unwrap_or(path).to_string_lossy()
}

fn prefix(text: &str, budget: usize) -> &str {
    let mut end = text.len().min(budget);
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    &text[..end]
}

fn excerpt(text: &str, budget: usize) -> String {
    let first = prefix(text, budget);
    if first.len() == text.len() {
        first.to_owned()
    } else {
        format!("{first}…")
    }
}

pub(crate) fn load_text(path: &Path) -> Result<String, String> {
    let metadata = fs::metadata(path).map_err(reason)?;
    if !metadata.is_file() || metadata.len() > FILE_BYTES as u64 {
        return Err(format!(
            "Expected a regular text file up to {FILE_BYTES} bytes"
        ));
    }
    let mut text = String::new();
    File::open(path)
        .map_err(reason)?
        .take(FILE_BYTES as u64 + 1)
        .read_to_string(&mut text)
        .map_err(reason)?;
    if text.len() > FILE_BYTES || text.contains('\0') {
        return Err("File is too large or contains binary data".into());
    }
    Ok(text)
}

struct Listing {
    text: String,
    truncated: bool,
}

impl Listing {
    fn new() -> Self {
        Self {
            text: String::new(),
            truncated: false,
        }
    }

    fn line(&mut self, line: &str) -> bool {
        if self.text.len() + line.len() + 1 > OUTPUT_BYTES {
            self.truncated = true;
            return false;
        }
        self.text.push_str(line);
        self.text.push('\n');
        true
    }

    fn finish(mut self, empty: &str) -> String {
        if self.truncated {
            self.text
                .push_str("[output limited; narrow the path, query, or line range]");
        } else if self.text.is_empty() {
            self.text.push_str(empty);
        }
        self.text
    }
}

fn read_file(path: &Path, args: &Value) -> Result<String, String> {
    let start = number(args, "start_line", 1, usize::MAX)?;
    let limit = number(args, "max_lines", 100, 200)?;
    let text = load_text(path)?;
    let mut output = Listing::new();
    for (i, line) in text.lines().enumerate().skip(start - 1) {
        if i - (start - 1) >= limit {
            output.truncated = true;
            break;
        }
        if !output.line(&format!("{}\t{}", i + 1, excerpt(line, 2048))) {
            break;
        }
    }
    Ok(output.finish("[no lines in this range]"))
}

fn find_in_line(line: &str, needle: &str, needle_lower: Option<&str>) -> Option<usize> {
    if let Some(lower_q) = needle_lower {
        if line.is_ascii() && lower_q.is_ascii() {
            let h = line.as_bytes();
            let n = lower_q.as_bytes();
            return h.windows(n.len()).position(|w| w.eq_ignore_ascii_case(n));
        }
        let hit = line.to_lowercase().find(lower_q)?;
        // Unicode lowercasing can change byte lengths. Return an offset in the
        // original line so long excerpts still include the matching text.
        let mut end = 0;
        line.char_indices().find_map(|(index, ch)| {
            end += ch.to_lowercase().map(char::len_utf8).sum::<usize>();
            (hit < end).then_some(index)
        })
    } else {
        line.find(needle)
    }
}

fn explore(
    root: &Path,
    start: &Path,
    depth: usize,
    query: Option<(&str, bool)>,
) -> Result<String, String> {
    let ignore = crate::policy::load_root_gitignore(root).map_err(|e| e.to_string())?;
    let needle_lower = query.and_then(|(q, ci)| ci.then(|| q.to_lowercase()));
    let mut output = Listing::new();
    let mut stack = vec![(start.to_path_buf(), 0)];
    let mut seen = 0;
    let mut scanned_bytes = 0;
    while let Some((path, level)) = stack.pop() {
        let meta = fs::symlink_metadata(&path).map_err(reason)?;
        let label = display_path(root, &path);
        if query.is_none() && (level > 0 || !meta.is_dir()) {
            let marker = if meta.is_dir() {
                "/"
            } else if meta.is_symlink() {
                "@"
            } else {
                ""
            };
            if !output.line(&format!("{label}{marker}")) {
                break;
            }
        }
        if meta.is_dir() && level < depth {
            let mut paths = Vec::new();
            for entry in fs::read_dir(&path).map_err(reason)? {
                seen += 1;
                if seen > WALK_ENTRIES {
                    output.truncated = true;
                    break;
                }
                let entry = entry.map_err(reason)?;
                let is_dir = entry.file_type().map_err(reason)?.is_dir();
                let fname = entry.file_name();
                let name = fname.to_string_lossy();
                if crate::policy::is_secret_name(&name)
                    || (is_dir && crate::policy::is_ignored_dir(&name))
                    || (!is_dir && query.is_some() && crate::policy::is_binary_asset(&name))
                {
                    continue;
                }
                let entry_path = entry.path();
                if ignore.matched(&entry_path, is_dir).is_ignore() {
                    continue;
                }
                paths.push(entry_path);
            }
            paths.sort_unstable();
            stack.extend(paths.into_iter().rev().map(|p| (p, level + 1)));
        } else if let Some((needle, _)) = query {
            if !meta.is_file() || meta.len() > FILE_BYTES as u64 {
                continue;
            }
            scanned_bytes += meta.len();
            if scanned_bytes > SEARCH_BYTES as u64 {
                output.truncated = true;
                break;
            }
            let Ok(text) = load_text(&path) else { continue };
            for (i, line) in text.lines().enumerate() {
                if let Some(index) = find_in_line(line, needle, needle_lower.as_deref()) {
                    let mut left = index.min(line.len()).saturating_sub(80);
                    while !line.is_char_boundary(left) {
                        left += 1;
                    }
                    let hit = excerpt(&line[left..], 280);
                    if !output.line(&format!("{label}:{}: {hit}", i + 1)) {
                        return Ok(output.finish(""));
                    }
                }
            }
        }
    }
    Ok(output.finish(if query.is_some() {
        "[no matches]"
    } else {
        "[empty directory]"
    }))
}

fn confirm(approval: &mut dyn FnMut(&str) -> bool, request: &str) -> Result<(), String> {
    approval(request)
        .then_some(())
        .ok_or_else(|| "User declined this operation".into())
}

pub(crate) fn preview(value: &str, marker: &str) -> String {
    if value.is_empty() {
        return "[empty text]".into();
    }
    let mut shown = String::new();
    for line in value.split_terminator('\n') {
        shown.push_str(marker);
        for ch in line.chars() {
            if ch == '\t' {
                shown.push(ch);
            } else if ch.is_control()
                || matches!(ch, '\u{061c}' | '\u{200e}'..='\u{200f}' | '\u{2028}'..='\u{202e}' | '\u{2066}'..='\u{2069}')
            {
                shown.extend(ch.escape_unicode());
            } else {
                shown.push(ch);
            }
        }
        shown.push('\n');
    }
    if value.ends_with('\n') {
        shown.pop();
    } else {
        shown.push_str("\\ No trailing newline in this text");
    }
    shown
}

fn change_file(
    root: &Path,
    name: &str,
    args: &Value,
    approval: &mut dyn FnMut(&str) -> bool,
) -> Result<String, String> {
    let raw = required(args, "path")?;
    let path = resolve(root, raw)?;
    let (original, changed, offset, detail) = if name == "write_file" {
        if path.try_exists().map_err(reason)? {
            return Err("File already exists. Use edit_file with its current text.".into());
        }
        let content = required(args, "content")?;
        (
            None,
            content.to_owned(),
            0usize,
            format!(
                "Create {raw:?} ({} bytes)\n{}",
                content.len(),
                preview(content, "+ ")
            ),
        )
    } else {
        let text = load_text(&path)?;
        let old = required(args, "old_text")?;
        let new = required(args, "new_text")?;
        if old.is_empty() {
            return Err("old_text must be non-empty".into());
        }
        let first = text
            .find(old)
            .ok_or("old_text was not found; read the current file")?;
        let next = first + old.chars().next().unwrap().len_utf8();
        if text[next..].contains(old) {
            return Err("old_text matches more than once; include surrounding text".into());
        }
        let changed = text.replacen(old, new, 1);
        let detail = format!(
            "Edit {raw:?}\n{}\n{}",
            preview(old, "- "),
            preview(new, "+ ")
        );
        (Some(text), changed, first, detail)
    };
    if changed.len() > FILE_BYTES || changed.contains('\0') {
        return Err("Result is too large or contains binary data".into());
    }
    confirm(approval, &detail)?;
    if resolve(root, raw)? != path {
        return Err("Path changed during approval; retry".into());
    }
    publish(&path, original.as_deref(), &changed)?;
    Ok(json!({"saved": raw, "bytes": changed.len(), "rewind": {
        "offset": offset, "before": original.as_deref().map(digest), "after": digest(&changed)
    }})
    .to_string())
}

pub(crate) fn digest(text: &str) -> String {
    format!("{:x}", Sha256::digest(text.as_bytes()))
}

pub(crate) fn publish(path: &Path, original: Option<&str>, changed: &str) -> Result<(), String> {
    let parent = path.parent().ok_or("File needs a parent directory")?;
    fs::create_dir_all(parent).map_err(reason)?;
    let temp = parent.join(format!(
        ".luma-write-{}-{}",
        std::process::id(),
        TEMP_ID.fetch_add(1, Ordering::Relaxed)
    ));
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&temp)
        .map_err(reason)?;
    let result = (|| -> Result<(), String> {
        if original.is_some() {
            file.set_permissions(fs::metadata(path).map_err(reason)?.permissions())
                .map_err(reason)?;
        }
        file.write_all(changed.as_bytes()).map_err(reason)?;
        file.sync_all().map_err(reason)?;
        if let Some(before) = original {
            if load_text(path)? != before {
                return Err("File changed during the edit; read it again".into());
            }
            fs::rename(&temp, path).map_err(reason)?;
        } else {
            match fs::hard_link(&temp, path) {
                Ok(()) => {}
                Err(err)
                    if matches!(
                        err.kind(),
                        ErrorKind::Unsupported | ErrorKind::PermissionDenied
                    ) =>
                {
                    // Publish the completed file without exposing a partial write or
                    // replacing a destination created while the edit was in progress.
                    let source = CString::new(temp.as_os_str().as_bytes())
                        .map_err(|e| e.to_string())?;
                    let dest = CString::new(path.as_os_str().as_bytes())
                        .map_err(|e| e.to_string())?;
                    let rc = unsafe {
                        libc::renameat2(
                            libc::AT_FDCWD, source.as_ptr(), libc::AT_FDCWD, dest.as_ptr(),
                            libc::RENAME_NOREPLACE,
                        )
                    };
                    if rc != 0 {
                        return Err(reason(std::io::Error::last_os_error()));
                    }
                }
                Err(err) => return Err(reason(err)),
            }
        }
        Ok(())
    })();
    let _ = fs::remove_file(&temp);
    result?;
    Ok(())
}

// SIGINT normally targets luma's foreground terminal group. Its command runs in a
// separate group so we can stop descendants as well as the immediate child.
static INTERRUPTED: AtomicBool = AtomicBool::new(false);
static SIGNAL_LOCK: Mutex<()> = Mutex::new(());

extern "C" fn command_sigint(_: libc::c_int) {
    INTERRUPTED.store(true, Ordering::Relaxed);
}

struct CommandInterrupt {
    previous: libc::sigaction,
    _lock: MutexGuard<'static, ()>,
}

impl CommandInterrupt {
    fn install() -> Result<Self, String> {
        let lock = SIGNAL_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        INTERRUPTED.store(false, Ordering::Relaxed);
        // Both sigaction structs are plain C data. The handler only sets an atomic flag.
        unsafe {
            let mut handler: libc::sigaction = std::mem::zeroed();
            handler.sa_sigaction = command_sigint as *const () as usize;
            handler.sa_flags = libc::SA_RESTART;
            libc::sigemptyset(&mut handler.sa_mask);
            let mut previous = std::mem::zeroed();
            if libc::sigaction(libc::SIGINT, &handler, &mut previous) != 0 {
                return Err(reason(std::io::Error::last_os_error()));
            }
            Ok(Self {
                previous,
                _lock: lock,
            })
        }
    }
}

impl Drop for CommandInterrupt {
    fn drop(&mut self) {
        unsafe {
            libc::sigaction(libc::SIGINT, &self.previous, std::ptr::null_mut());
        }
    }
}

fn run_command(
    root: &Path,
    args: &Value,
    approval: &mut dyn FnMut(&str) -> bool,
) -> Result<String, String> {
    let argv = args
        .get("argv")
        .and_then(Value::as_array)
        .ok_or("Expected an argv array")?
        .iter()
        .map(|v| v.as_str().ok_or("Every argv entry must be a string"))
        .collect::<Result<Vec<_>, _>>()?;
    let program = argv
        .first()
        .filter(|p| !p.is_empty())
        .ok_or("argv must start with an executable")?;
    let cwd = resolve(root, optional_path(args, "cwd")?)?;
    if !cwd.is_dir() {
        return Err("Working directory does not exist".into());
    }
    let seconds = number(args, "timeout_seconds", 60, 300)?;
    confirm(
        approval,
        &format!("Run locally in {cwd:?} (limit {seconds}s)\n{argv:?}"),
    )?;

    if resolve(root, optional_path(args, "cwd")?)? != cwd {
        return Err("Working directory changed during approval; retry".into());
    }

    // A nonblocking socket merges both output streams without reader threads that can outlive a command.
    let (mut reader, writer) = UnixStream::pair().map_err(reason)?;
    reader.set_nonblocking(true).map_err(reason)?;
    let stdout: OwnedFd = writer.try_clone().map_err(reason)?.into();
    let stderr: OwnedFd = writer.into();
    let _interrupt = CommandInterrupt::install()?;
    let mut child = Command::new(program)
        .args(&argv[1..])
        .current_dir(&cwd)
        .process_group(0)
        .stdin(Stdio::null())
        .stdout(Stdio::from(stdout))
        .stderr(Stdio::from(stderr))
        .spawn()
        .map_err(reason)?;
    let deadline = Instant::now() + Duration::from_secs(seconds as u64);
    let mut captured = Vec::new();
    let mut omitted = false;
    let mut buf = [0_u8; 8192];
    let mut status = None;
    let mut timed_out = false;
    loop {
        let mut eof = false;
        // Limit each drain so a continually writing child still reaches the timeout check.
        for _ in 0..32 {
            match reader.read(&mut buf) {
                Ok(0) => {
                    eof = true;
                    break;
                }
                Ok(n) => {
                    captured.extend_from_slice(&buf[..n]);
                    if captured.len() > OUTPUT_BYTES {
                        // Keep the initial command context and the final diagnostics.
                        captured.drain(OUTPUT_BYTES / 2..captured.len() - OUTPUT_BYTES / 2);
                        omitted = true;
                    }
                }
                Err(err) if err.kind() == ErrorKind::WouldBlock => break,
                Err(err) if err.kind() == ErrorKind::Interrupted => continue,
                Err(err) => return Err(reason(err)),
            }
        }
        if status.is_none() {
            status = child.try_wait().map_err(reason)?;
        }
        let interrupted = INTERRUPTED.load(Ordering::Relaxed);
        if interrupted || Instant::now() >= deadline {
            // process_group(0) makes the child's PID the process group ID.
            unsafe {
                libc::kill(-(child.id() as i32), libc::SIGKILL);
            }
            status = Some(child.wait().map_err(reason)?);
            if interrupted {
                return Err(COMMAND_INTERRUPTED.into());
            }
            timed_out = true;
            break;
        }
        if status.is_some() && eof {
            break;
        }
        std::thread::sleep(Duration::from_millis(15));
    }
    let state = if timed_out {
        format!("timed out after {seconds}s")
    } else {
        status.unwrap().to_string()
    };
    if omitted {
        captured.splice(
            OUTPUT_BYTES / 2..OUTPUT_BYTES / 2,
            b"\n[output limited]\n".iter().copied(),
        );
    }
    Ok(format!("{state}\n{}", String::from_utf8_lossy(&captured)))
}

pub fn execute(
    root: &Path,
    name: &str,
    args: &Value,
    approval: &mut dyn FnMut(&str) -> bool,
) -> Result<String, String> {
    let root = fs::canonicalize(root).map_err(reason)?;
    if !args.is_object() {
        return Err("Tool arguments must be a JSON object".into());
    }
    match name {
        "list_files" => explore(
            &root,
            &resolve(&root, optional_path(args, "path")?)?,
            number(args, "depth", 2, 8)?,
            None,
        ),
        "search_files" => {
            let query = required(args, "query")?;
            if query.is_empty() {
                return Err("query must be non-empty".into());
            }
            let ci = args
                .get("case_insensitive")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            explore(
                &root,
                &resolve(&root, optional_path(args, "path")?)?,
                usize::MAX,
                Some((query, ci)),
            )
        }
        "read_file" => read_file(&resolve(&root, required(args, "path")?)?, args),
        "write_file" | "edit_file" => change_file(&root, name, args, approval),
        "run_command" => run_command(&root, args, approval),
        _ => Err(format!("Unknown tool {name:?}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::symlink;

    struct Workspace(PathBuf);

    impl Workspace {
        fn new() -> Self {
            let path = std::env::temp_dir().join(format!(
                "luma-tools-test-{}-{}",
                std::process::id(),
                TEMP_ID.fetch_add(1, Ordering::Relaxed)
            ));
            fs::create_dir(&path).unwrap();
            Self(path)
        }

        fn call(&self, name: &str, args: Value, allow: bool) -> Result<String, String> {
            execute(&self.0, name, &args, &mut |_| allow)
        }
    }

    impl Drop for Workspace {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn write_edit_search_and_read() {
        let ws = Workspace::new();
        let file = json!({"path":"nested/file","content":"one\ntwo\n"});
        assert!(ws.call("write_file", file.clone(), false).is_err());
        assert!(!ws.0.join("nested").exists());
        ws.call("write_file", file.clone(), true).unwrap();
        assert!(ws.call("write_file", file, true).is_err());
        ws.call(
            "edit_file",
            json!({"path":"nested/file","old_text":"two","new_text":"three"}),
            true,
        )
        .unwrap();
        assert_eq!(
            ws.call(
                "read_file",
                json!({"path":"nested/file","start_line":2}),
                false
            )
            .unwrap(),
            "2\tthree\n"
        );
        assert!(
            ws.call("search_files", json!({"query":"three"}), false)
                .unwrap()
                .contains("nested/file:2: three")
        );
    }

    #[test]
    fn reject_escapes_and_overlapping_edits() {
        let ws = Workspace::new();
        let outside = Workspace::new();
        symlink(&outside.0, ws.0.join("link")).unwrap();
        assert!(
            ws.call(
                "write_file",
                json!({"path":"link/missing/new","content":"x"}),
                true
            )
            .is_err()
        );
        assert!(ws.call("list_files", json!({"path":".."}), false).is_err());
        fs::write(ws.0.join("a"), "aaa").unwrap();
        assert!(
            ws.call(
                "edit_file",
                json!({"path":"a","old_text":"aa","new_text":"b"}),
                true
            )
            .is_err()
        );
    }

    #[test]
    fn command_requires_consent_and_preserves_arguments() {
        let ws = Workspace::new();
        let cmd = json!({"argv":["printf","%s","$(touch injected)"]});
        assert!(ws.call("run_command", cmd.clone(), false).is_err());
        assert!(
            ws.call("run_command", cmd, true)
                .unwrap()
                .contains("$(touch injected)")
        );
        assert!(!ws.0.join("injected").exists());
    }

    #[test]
    fn command_times_out_with_descendant_pipe_open() {
        let ws = Workspace::new();
        let start = Instant::now();
        let result = ws
            .call(
                "run_command",
                json!({"argv":["sh","-c","sleep 20 & wait"],"timeout_seconds":1}),
                true,
            )
            .unwrap();
        assert!(result.contains("timed out after 1s"));
        assert!(start.elapsed() < Duration::from_secs(5));
    }

    #[test]
    fn long_command_keeps_final_diagnostics() {
        let ws = Workspace::new();
        let result = ws.call("run_command", json!({
            "argv":["sh","-c","printf 'start\\n'; head -c 20000 /dev/zero | tr '\\000' x; printf '\\nfinal diagnosis\\n' >&2; exit 3"]
        }), true).unwrap();
        assert!(result.starts_with("exit status: 3\nstart"));
        assert!(result.contains("[output limited]"));
        assert!(result.ends_with("final diagnosis\n"));
        assert!(result.len() < OUTPUT_BYTES + 100);
    }

    #[test]
    fn previews_show_every_line_and_escape_terminal_controls() {
        let ws = Workspace::new();
        let old = "old\nsecond line\n";
        let new = format!("line one\n{}\nlast\u{1b}[31m\u{202e}\r\n", "x".repeat(1500));
        fs::write(ws.0.join("file"), old).unwrap();
        let mut shown = String::new();
        let deny = execute(
            &ws.0,
            "edit_file",
            &json!({"path":"file","old_text":old,"new_text":new}),
            &mut |s| {
                shown.push_str(s);
                false
            },
        );
        assert!(deny.is_err());
        assert!(shown.contains("- old\n- second line\n+ line one\n"));
        assert!(shown.contains(&"x".repeat(1500)));
        assert!(shown.ends_with("+ last\\u{1b}[31m\\u{202e}\\u{d}"));
        assert_eq!(fs::read_to_string(ws.0.join("file")).unwrap(), old);
        assert_eq!(
            preview("a\nb", "+ "),
            "+ a\n+ b\n\\ No trailing newline in this text"
        );
    }

    #[test]
    fn command_interrupt_kills_descendant_group() {
        let ws = Workspace::new();
        // A descendant would create "leak" after interruption if only its parent were killed.
        // The command sends SIGINT only once the handler and descendant are both in place.
        let result = ws.call(
            "run_command",
            json!({
                "argv": ["sh", "-c", "(sleep 0.3; touch leak) & kill -INT \"$PPID\"; wait"],
                "timeout_seconds": 3
            }),
            true,
        );
        assert_eq!(result.unwrap_err(), COMMAND_INTERRUPTED);
        std::thread::sleep(Duration::from_millis(500));
        assert!(!ws.0.join("leak").exists());
    }
}
