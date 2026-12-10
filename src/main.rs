use spanmdl::bench::{export_locomo, run_bench};
use spanmdl::cli::{run_index, run_search_index_with_embedding, run_search_with_embedding};
use spanmdl::embed::EmbeddingConfig;
use spanmdl::mcp::run_mcp;
use std::path::PathBuf;

fn usage() {
    eprintln!(
        "spanmdl\n\
         USAGE:\n\
           spanmdl search <path>... --query <text> [--budget N] [--embed-url URL] [--embed-model NAME] [--json]\n\
           spanmdl index <path>... --out <file.spanmdl> [--json]\n\
           spanmdl search --index <file.spanmdl> --query <text> [--sync] [--budget N] [--embed-url URL] [--embed-model NAME] [--json]\n\
           spanmdl mcp [--index <file.spanmdl>]\n\
           spanmdl bench [--code-dir DIR] [--data-dir DIR] [--medium-limit N] [--compare-bm25]\n\
           spanmdl export-locomo --data <locomo10.json> --budget N --out <path.jsonl> [--limit K]"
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
            let mut sync = false;
            let mut index_path: Option<PathBuf> = None;
            let mut embed_url: Option<String> = None;
            let mut embed_model: Option<String> = None;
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
                    "--index" => {
                        index += 1;
                        index_path = args.get(index).map(PathBuf::from);
                    }
                    "--embed-url" => {
                        index += 1;
                        embed_url = args.get(index).cloned();
                    }
                    "--embed-model" => {
                        index += 1;
                        embed_model = args.get(index).cloned();
                    }
                    "--sync" => sync = true,
                    "--json" => json = true,
                    flag if flag.starts_with("--") => {
                        return_error(format!("unknown search flag {flag}"));
                    }
                    path => paths.push(PathBuf::from(path)),
                }
                index += 1;
            }
            let Some(query) = query else {
                usage();
                std::process::exit(2);
            };
            if embed_model.is_some() && embed_url.is_none() {
                return_error("--embed-model requires --embed-url".into());
            }
            let embedding = embed_url.map(|url| EmbeddingConfig {
                url,
                model: embed_model,
            });
            match index_path {
                Some(index_path) => {
                    if !paths.is_empty() {
                        return_error(
                            "search accepts either <path>... or --index <file.spanmdl>".into(),
                        );
                    }
                    run_search_index_with_embedding(
                        &index_path,
                        &query,
                        budget,
                        json,
                        sync,
                        embedding.as_ref(),
                    )
                }
                None => {
                    if paths.is_empty() {
                        usage();
                        std::process::exit(2);
                    }
                    if sync {
                        return_error("--sync requires --index <file.spanmdl>".into());
                    }
                    run_search_with_embedding(&paths, &query, budget, json, embedding.as_ref())
                }
            }
        }
        "index" => {
            let mut paths = Vec::new();
            let mut out: Option<PathBuf> = None;
            let mut json = false;
            let mut index = 1usize;
            while index < args.len() {
                match args[index].as_str() {
                    "--out" => {
                        index += 1;
                        out = args.get(index).map(PathBuf::from);
                    }
                    "--json" => json = true,
                    flag if flag.starts_with("--") => {
                        return_error(format!("unknown index flag {flag}"));
                    }
                    path => paths.push(PathBuf::from(path)),
                }
                index += 1;
            }
            let Some(out) = out else {
                usage();
                std::process::exit(2);
            };
            if paths.is_empty() {
                usage();
                std::process::exit(2);
            }
            run_index(&paths, &out, json)
        }
        "mcp" => {
            let mut index_path: Option<PathBuf> = None;
            let mut index = 1usize;
            while index < args.len() {
                match args[index].as_str() {
                    "--index" => {
                        index += 1;
                        index_path = args.get(index).map(PathBuf::from);
                    }
                    flag => return_error(format!("unknown mcp flag {flag}")),
                }
                index += 1;
            }
            run_mcp(index_path)
        }
        "bench" => {
            let mut code_dir = PathBuf::from(".");
            let mut data_dir = PathBuf::from("data");
            let mut medium_limit = 100usize;
            let mut compare_bm25 = false;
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
                    "--medium-limit" => {
                        index += 1;
                        medium_limit = args
                            .get(index)
                            .and_then(|value| value.parse().ok())
                            .unwrap_or(100);
                    }
                    "--compare-bm25" => compare_bm25 = true,
                    flag => return_error(format!("unknown bench flag {flag}")),
                }
                index += 1;
            }
            run_bench(&code_dir, &data_dir, medium_limit, compare_bm25)
                .map_err(|error| error.to_string())
        }
        "export-locomo" => {
            let mut data: Option<PathBuf> = None;
            let mut out: Option<PathBuf> = None;
            let mut budget: Option<usize> = None;
            let mut limit: Option<usize> = None;
            let mut index = 1usize;
            while index < args.len() {
                match args[index].as_str() {
                    "--data" => {
                        index += 1;
                        data = args.get(index).map(PathBuf::from);
                    }
                    "--out" => {
                        index += 1;
                        out = args.get(index).map(PathBuf::from);
                    }
                    "--budget" => {
                        index += 1;
                        budget = args.get(index).and_then(|value| value.parse().ok());
                    }
                    "--limit" => {
                        index += 1;
                        limit = args.get(index).and_then(|value| value.parse().ok());
                    }
                    flag => return_error(format!("unknown export-locomo flag {flag}")),
                }
                index += 1;
            }
            let (Some(data), Some(out), Some(budget)) = (data, out, budget) else {
                usage();
                std::process::exit(2);
            };
            export_locomo(&data, budget, &out, limit)
                .map(|rows| println!("[Export] rows={rows} out={}", out.display()))
                .map_err(|error| error.to_string())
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
