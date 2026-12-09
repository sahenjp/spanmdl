use spanmdl::bench::run_bench;
use spanmdl::cli::run_search;
use spanmdl::mcp::run_mcp;
use std::path::PathBuf;

fn usage() {
    eprintln!(
        "spanmdl\n\
         USAGE:\n\
           spanmdl search <path>... --query <text> [--budget N] [--json]\n\
           spanmdl mcp\n\
           spanmdl bench [--code-dir DIR] [--data-dir DIR]"
    );
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(command) = args.first().map(String::as_str) else {
        usage();
        std::process::exit(2);
    };
    let result = match command {
        "search" => {
            let mut paths = Vec::new();
            let mut query: Option<String> = None;
            let mut budget = 2000usize;
            let mut json = false;
            let mut index = 1usize;
            while index < args.len() {
                match args[index].as_str() {
                    "--query" => {
                        index += 1;
                        query = args.get(index).cloned();
                    }
                    "--budget" => {
                        index += 1;
                        budget = args
                            .get(index)
                            .and_then(|value| value.parse().ok())
                            .unwrap_or(2000);
                    }
                    "--json" => json = true,
                    flag if flag.starts_with("--") => {
                        return_error(format!("unknown search flag {flag}"));
                    }
                    path => paths.push(PathBuf::from(path)),
                }
                index += 1;
            }
            if paths.is_empty() || query.is_none() {
                usage();
                std::process::exit(2);
            }
            run_search(&paths, &query.unwrap_or_default(), budget, json)
        }
        "mcp" => run_mcp(),
        "bench" => {
            let mut code_dir = PathBuf::from(".");
            let mut data_dir = PathBuf::from("data");
            let mut index = 1usize;
            while index < args.len() {
                match args[index].as_str() {
                    "--code-dir" => {
                        index += 1;
                        if let Some(value) = args.get(index) {
                            code_dir = PathBuf::from(value);
                        }
                    }
                    "--data-dir" => {
                        index += 1;
                        if let Some(value) = args.get(index) {
                            data_dir = PathBuf::from(value);
                        }
                    }
                    flag => return_error(format!("unknown bench flag {flag}")),
                }
                index += 1;
            }
            run_bench(&code_dir, &data_dir).map_err(|error| error.to_string())
        }
        "--help" | "-h" | "help" => {
            usage();
            Ok(())
        }
        other => {
            usage();
            Err(format!("unknown command {other}"))
        }
    };
    if let Err(message) = result {
        eprintln!("spanmdl: {message}");
        std::process::exit(1);
    }
}

fn return_error(message: String) -> ! {
    eprintln!("spanmdl: {message}");
    std::process::exit(2)
}
