//! The LOCALAI terminal mark. Kept as text so it works over SSH and in scrollback.
use std::fmt::Write;

const MARK: [&str; 6] = [
    "██╗      ██████╗  ██████╗ █████╗ ██╗      █████╗ ██╗",
    "██║     ██╔═══██╗██╔════╝██╔══██╗██║     ██╔══██╗██║",
    "██║     ██║   ██║██║     ███████║██║     ███████║██║",
    "██║     ██║   ██║██║     ██╔══██║██║     ██╔══██║██║",
    "███████╗╚██████╔╝╚██████╗██║  ██║███████╗██║  ██║██║",
    "╚══════╝ ╚═════╝  ╚═════╝╚═╝  ╚═╝╚══════╝╚═╝  ╚═╝╚═╝",
];

pub fn banner(model: &str, columns: usize, tty: bool) -> String {
    let model: String = model.chars().filter(|c| !c.is_control()).collect();
    let dumb = std::env::var("TERM").is_ok_and(|v| v == "dumb");
    if !tty || dumb || columns < 55 {
        return format!("Luma · LOCALAI · {model}\n");
    }
    let color = std::env::var_os("NO_COLOR").is_none();
    let mut out = String::new();
    for line in MARK {
        out.push(' ');
        let mut last = "";
        for c in line.chars() {
            let tone = if c == '█' {
                "\x1b[38;2;126;208;211m"
            } else {
                "\x1b[38;2;82;146;150m"
            };
            if color && tone != last {
                out.push_str(tone);
                last = tone;
            }
            out.push(c);
        }
        if color {
            out.push_str("\x1b[0m");
        }
        out.push('\n');
    }
    if color {
        writeln!(
            out,
            " \x1b[1mLOCAL ASSISTANT\x1b[0m  \x1b[90m·  {model}\x1b[0m"
        )
        .unwrap();
    } else {
        writeln!(out, " LOCAL ASSISTANT  ·  {model}").unwrap();
    }
    out
}
