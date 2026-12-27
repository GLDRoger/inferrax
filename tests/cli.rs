use std::process::Command;

#[test]
fn times_a_verified_block_not_tokens() {
    let result = Command::new(env!("CARGO_BIN_EXE_inferrax"))
        .args(["bench", "--small"])
        .output()
        .unwrap();
    assert!(result.status.success(), "{result:?}");
    let text = String::from_utf8(result.stdout).unwrap();
    let field = |key: &str| -> f64 {
        text.split_whitespace()
            .find_map(|part| part.strip_prefix(key))
            .unwrap_or_else(|| panic!("missing {key} in {text}"))
            .parse()
            .unwrap()
    };
    assert!(text.contains("device="));
    assert!(text.contains("resident_moe_block"));
    assert_eq!(field("width="), 320.0);
    assert_eq!(field("top_k="), 8.0);
    assert!(field("warmup=") > 0.0 && field("samples=") >= 20.0);
    assert!(field("p50_us=") > 0.0);
    assert!(field("p95_us=") >= field("p50_us="));
    assert!((0.0..0.001).contains(&field("max_abs_error=")));
    assert!(!text.contains("tokens/s"));
}

#[test]
fn refuses_unknown_benchmark_options() {
    let result = Command::new(env!("CARGO_BIN_EXE_inferrax"))
        .args(["bench", "--unknown"])
        .output()
        .unwrap();
    assert!(!result.status.success());
    assert!(String::from_utf8_lossy(&result.stderr).contains("Usage:"));
}

#[test]
fn help_and_version_commands_succeed_cleanly() {
    for args in [
        &["--help"][..],
        &["-h"],
        &["help"],
        &["help", "serve"],
        &["help", "launch"],
        &["help", "chat"],
        &["help", "pack"],
        &["help", "convert"],
        &["help", "push"],
        &["help", "inspect"],
        &["serve", "--help"],
        &["launch", "--help"],
        &["chat", "--help"],
        &["pack", "--help"],
        &["push", "--help"],
        &["inspect", "--help"],
    ] {
        let out = Command::new(env!("CARGO_BIN_EXE_inferrax"))
            .args(args)
            .output()
            .unwrap();
        assert!(out.status.success(), "args={args:?} out={out:?}");
        let text = String::from_utf8(out.stdout).unwrap();
        assert!(text.contains("Usage:"), "args={args:?} stdout={text}");
    }
    let ver = Command::new(env!("CARGO_BIN_EXE_inferrax"))
        .arg("--version")
        .output()
        .unwrap();
    assert!(ver.status.success());
    assert!(String::from_utf8(ver.stdout).unwrap().contains("inferrax"));
}

#[test]
fn cli_pack_and_inspect_verify_roundtrip() {
    let dir = std::env::temp_dir().join(format!("inferrax-cli-rax-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let src = dir.join("src");
    std::fs::create_dir_all(&src).unwrap();
    std::fs::write(
        src.join("config.json"),
        r#"{"model_type":"test","num_hidden_layers":1,"hidden_size":64}"#,
    )
    .unwrap();
    // Minimal SafeTensors file with one 64x64 F32 matrix.
    let vals: Vec<u8> = (0..64 * 64)
        .flat_map(|i| ((i as f32) * 0.001).to_le_bytes())
        .collect();
    let mut hdr = format!(
        r#"{{"proj.weight":{{"dtype":"F32","shape":[64,64],"data_offsets":[0,{}]}}}}"#,
        vals.len()
    );
    while !hdr.len().is_multiple_of(8) {
        hdr.push(' ');
    }
    let mut st_bytes = (hdr.len() as u64).to_le_bytes().to_vec();
    st_bytes.extend_from_slice(hdr.as_bytes());
    st_bytes.extend_from_slice(&vals);
    std::fs::write(src.join("model.safetensors"), st_bytes).unwrap();

    let out_rax = dir.join("packed.rax");
    let pack_out = Command::new(env!("CARGO_BIN_EXE_inferrax"))
        .args(["pack", src.to_str().unwrap(), "--out", out_rax.to_str().unwrap(), "--quant", "mxfp4"])
        .output()
        .unwrap();
    assert!(pack_out.status.success(), "pack failed: {pack_out:?}");
    let pack_stdout = String::from_utf8_lossy(&pack_out.stdout);
    assert!(pack_stdout.contains("packed path="), "stdout={pack_stdout}");

    let insp_out = Command::new(env!("CARGO_BIN_EXE_inferrax"))
        .args(["inspect", out_rax.to_str().unwrap(), "proj", "--verify"])
        .output()
        .unwrap();
    assert!(insp_out.status.success(), "inspect failed: {insp_out:?}");
    let insp_stdout = String::from_utf8_lossy(&insp_out.stdout);
    assert!(insp_stdout.contains("format=rax"), "stdout={insp_stdout}");
    assert!(insp_stdout.contains("integrity=ok"), "stdout={insp_stdout}");
    assert!(insp_stdout.contains("proj.weight"), "stdout={insp_stdout}");

    // Unauthenticated push must fail fast with an actionable HF_TOKEN message.
    let push_out = Command::new(env!("CARGO_BIN_EXE_inferrax"))
        .env_remove("HF_TOKEN")
        .env_remove("HUGGING_FACE_HUB_TOKEN")
        .env("HF_HOME", dir.join("empty-hf-home"))
        .env("HOME", dir.join("empty-home"))
        .args(["push", out_rax.to_str().unwrap(), "org/test-rax"])
        .output()
        .unwrap();
    assert!(!push_out.status.success());
    let push_stderr = String::from_utf8_lossy(&push_out.stderr);
    assert!(
        push_stderr.contains("HF_TOKEN"),
        "expected actionable HF_TOKEN auth error, got: {push_stderr}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn cli_serve_launcher_spawns_xerxes_against_live_rax_server() {
    let dir = std::env::temp_dir().join(format!("inferrax-cli-launch-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let src = dir.join("src");
    std::fs::create_dir_all(&src).unwrap();

    // Minimal valid qwen3_next checkpoint so `Server::start` boots cleanly.
    let hidden = 64usize;
    let vocab = 64usize;
    std::fs::write(
        src.join("config.json"),
        format!(
            r#"{{"model_type":"qwen3_next","num_hidden_layers":1,"hidden_size":{hidden},"linear_num_key_heads":2,"linear_num_value_heads":2,"linear_key_head_dim":32,"linear_value_head_dim":32,"linear_conv_kernel_dim":2,"vocab_size":{vocab},"max_position_embeddings":64,"layer_types":["linear_attention"],"tie_word_embeddings":false,"rms_norm_eps":1e-6}}"#
        ),
    )
    .unwrap();
    let mut tok_vocab = String::from("{");
    for i in 0..vocab {
        if i > 0 {
            tok_vocab.push(',');
        }
        tok_vocab.push_str(&format!("\"t{i}\":{i}"));
    }
    tok_vocab.push('}');
    std::fs::write(
        src.join("tokenizer.json"),
        format!(
            r#"{{"version":"1.0","model":{{"type":"WordLevel","vocab":{tok_vocab},"unk_token":"t0"}},"pre_tokenizer":{{"type":"Whitespace"}}}}"#
        ),
    )
    .unwrap();

    // Build minimal SafeTensors payload matching qwen3_next layer 0.
    let specs: Vec<(&str, Vec<usize>, f32)> = vec![
        ("model.embed_tokens.weight", vec![vocab, hidden], 0.01),
        ("model.layers.0.input_layernorm.weight", vec![hidden], 1.0),
        ("model.layers.0.post_attention_layernorm.weight", vec![hidden], 1.0),
        ("model.layers.0.linear_attn.in_proj_qkvz.weight", vec![256, hidden], 0.01),
        ("model.layers.0.linear_attn.in_proj_ba.weight", vec![4, hidden], 0.01),
        ("model.layers.0.linear_attn.conv1d.weight", vec![192, 1, 2], 0.01),
        ("model.layers.0.linear_attn.A_log", vec![2], 0.0),
        ("model.layers.0.linear_attn.dt_bias", vec![2], 0.0),
        ("model.layers.0.linear_attn.norm.weight", vec![32], 1.0),
        ("model.layers.0.linear_attn.out_proj.weight", vec![hidden, hidden], 0.01),
        ("model.layers.0.mlp.gate_proj.weight", vec![hidden, hidden], 0.01),
        ("model.layers.0.mlp.up_proj.weight", vec![hidden, hidden], 0.01),
        ("model.layers.0.mlp.down_proj.weight", vec![hidden, hidden], 0.01),
        ("model.norm.weight", vec![hidden], 1.0),
        ("lm_head.weight", vec![vocab, hidden], 0.01),
    ];
    let mut data = Vec::new();
    let mut header_entries = Vec::new();
    for (name, shape, val) in &specs {
        let count: usize = shape.iter().product();
        let start = data.len();
        for _ in 0..count {
            data.extend_from_slice(&val.to_le_bytes());
        }
        let end = data.len();
        let shape_s: Vec<String> = shape.iter().map(|d| d.to_string()).collect();
        header_entries.push(format!(
            "\"{name}\":{{\"dtype\":\"F32\",\"shape\":[{}],\"data_offsets\":[{start},{end}]}}",
            shape_s.join(",")
        ));
    }
    let mut hdr = format!("{{{}}}", header_entries.join(","));
    while !hdr.len().is_multiple_of(8) {
        hdr.push(' ');
    }
    let mut st = (hdr.len() as u64).to_le_bytes().to_vec();
    st.extend_from_slice(hdr.as_bytes());
    st.extend_from_slice(&data);
    std::fs::write(src.join("model.safetensors"), st).unwrap();

    // Pack to standalone `.rax`, then launch `inferrax serve --model <rax> --harness xerxes`
    // with an isolated XERXES_HOME and stub executable.
    let rax_file = dir.join("tiny.rax");
    let pack = Command::new(env!("CARGO_BIN_EXE_inferrax"))
        .args(["pack", src.to_str().unwrap(), "--out", rax_file.to_str().unwrap(), "--quant", "mxfp4"])
        .output()
        .unwrap();
    assert!(pack.status.success(), "pack failed: {pack:?}");

    let xerxes_home = dir.join("xerxes-home");
    let captured = dir.join("captured.txt");
    let stub = dir.join("stub-xerxes.sh");
    std::fs::write(
        &stub,
        format!(
            "#!/bin/sh\nset -e\n\
             printf 'BASE=%s\\nMODEL=%s\\nARGS=%s\\n' \"$XERXES_BASE_URL\" \"$XERXES_MODEL\" \"$*\" > \"{}\"\n\
             test -f \"$XERXES_HOME/profiles.json\"\n",
            captured.display()
        ),
    )
    .unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&stub, std::fs::Permissions::from_mode(0o755)).unwrap();
    }

    let run = Command::new(env!("CARGO_BIN_EXE_inferrax"))
        .env("XERXES_HOME", &xerxes_home)
        .env("INFERRAX_HARNESS_BIN", &stub)
        .args([
            "serve",
            "--model",
            rax_file.to_str().unwrap(),
            "--harness",
            "xerxes",
            "--port",
            "0",
            "--max-model-len",
            "64",
            "--cc",
            "2",
            "--no-disk-cache",
            "--",
            "--resume",
            "check",
        ])
        .output()
        .unwrap();
    assert!(
        run.status.success(),
        "launcher serve failed: stdout={} stderr={}",
        String::from_utf8_lossy(&run.stdout),
        String::from_utf8_lossy(&run.stderr)
    );
    let stderr = String::from_utf8_lossy(&run.stderr);
    assert!(stderr.contains("Launching xerxes"), "stderr={stderr}");
    assert!(stderr.contains("SESSION DEBRIEF"), "stderr={stderr}");

    let cap = std::fs::read_to_string(&captured).unwrap();
    assert!(cap.contains("BASE=http://127.0.0.1:"), "cap={cap}");
    assert!(cap.contains("/v1\n"), "cap={cap}");
    assert!(cap.contains("ARGS=--resume check"), "cap={cap}");

    let profiles = std::fs::read_to_string(xerxes_home.join("profiles.json")).unwrap();
    assert!(profiles.contains("\"active\": \"inferrax\""), "profiles={profiles}");
    assert!(profiles.contains("\"context_limit\": 64"), "profiles={profiles}");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn cli_rejects_float_byte_size_overflow_negative_zero_and_strict_legacy_flags() {
    for bad in ["16777216.0t", "16777216t", "17179869184.0g", "-0.0g"] {
        let out = Command::new(env!("CARGO_BIN_EXE_inferrax"))
            .args(["serve", "--model", "/nonexistent", "--shared-cache-mib", bad])
            .output()
            .unwrap();
        assert_eq!(
            out.status.code(),
            Some(2),
            "expected exit 2 for --shared-cache-mib {bad}, got {out:?}"
        );
    }

    // Legacy generation rejects invalid boolean values and unsupported `--max-model-len`.
    let bad_bool = Command::new(env!("CARGO_BIN_EXE_inferrax"))
        .args(["generate", "/nonexistent", "hi", "2", "--offline=bogus"])
        .output()
        .unwrap();
    assert!(!bad_bool.status.success());
    assert!(
        String::from_utf8_lossy(&bad_bool.stderr).contains("invalid boolean"),
        "stderr={}",
        String::from_utf8_lossy(&bad_bool.stderr)
    );

    let bad_mml = Command::new(env!("CARGO_BIN_EXE_inferrax"))
        .args(["generate", "/nonexistent", "hi", "2", "--max-model-len", "64"])
        .output()
        .unwrap();
    assert!(!bad_mml.status.success());
    assert!(
        String::from_utf8_lossy(&bad_mml.stderr).contains("unknown generate option: --max-model-len"),
        "stderr={}",
        String::from_utf8_lossy(&bad_mml.stderr)
    );
}

#[test]
fn cli_generate_handles_leading_flags_double_dash_and_bundled_dflash2_draft() {
    let dir = std::env::temp_dir().join(format!("inferrax-cli-gen-edge-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let src = dir.join("model");
    std::fs::create_dir_all(src.join("draft")).unwrap();

    let hidden = 64usize;
    let vocab = 64usize;
    std::fs::write(
        src.join("config.json"),
        format!(
            r#"{{"model_type":"qwen3_next","num_hidden_layers":1,"hidden_size":{hidden},"linear_num_key_heads":2,"linear_num_value_heads":2,"linear_key_head_dim":32,"linear_value_head_dim":32,"linear_conv_kernel_dim":2,"vocab_size":{vocab},"max_position_embeddings":64,"layer_types":["linear_attention"],"tie_word_embeddings":false,"rms_norm_eps":1e-6}}"#
        ),
    )
    .unwrap();
    let mut tok_vocab = String::from("{");
    for i in 0..vocab {
        if i > 0 {
            tok_vocab.push(',');
        }
        tok_vocab.push_str(&format!("\"t{i}\":{i}"));
    }
    tok_vocab.push('}');
    std::fs::write(
        src.join("tokenizer.json"),
        format!(
            r#"{{"version":"1.0","model":{{"type":"WordLevel","vocab":{tok_vocab},"unk_token":"t0"}},"pre_tokenizer":{{"type":"Whitespace"}}}}"#
        ),
    )
    .unwrap();

    let specs: Vec<(&str, Vec<usize>, f32)> = vec![
        ("model.embed_tokens.weight", vec![vocab, hidden], 0.01),
        ("model.layers.0.input_layernorm.weight", vec![hidden], 1.0),
        ("model.layers.0.post_attention_layernorm.weight", vec![hidden], 1.0),
        ("model.layers.0.linear_attn.in_proj_qkvz.weight", vec![256, hidden], 0.01),
        ("model.layers.0.linear_attn.in_proj_ba.weight", vec![4, hidden], 0.01),
        ("model.layers.0.linear_attn.conv1d.weight", vec![192, 1, 2], 0.01),
        ("model.layers.0.linear_attn.A_log", vec![2], 0.0),
        ("model.layers.0.linear_attn.dt_bias", vec![2], 0.0),
        ("model.layers.0.linear_attn.norm.weight", vec![32], 1.0),
        ("model.layers.0.linear_attn.out_proj.weight", vec![hidden, hidden], 0.01),
        ("model.layers.0.mlp.gate_proj.weight", vec![hidden, hidden], 0.01),
        ("model.layers.0.mlp.up_proj.weight", vec![hidden, hidden], 0.01),
        ("model.layers.0.mlp.down_proj.weight", vec![hidden, hidden], 0.01),
        ("model.norm.weight", vec![hidden], 1.0),
        ("lm_head.weight", vec![vocab, hidden], 0.01),
    ];
    let mut data = Vec::new();
    let mut header_entries = Vec::new();
    for (name, shape, val) in &specs {
        let count: usize = shape.iter().product();
        let start = data.len();
        for _ in 0..count {
            data.extend_from_slice(&val.to_le_bytes());
        }
        let end = data.len();
        let shape_s: Vec<String> = shape.iter().map(|d| d.to_string()).collect();
        header_entries.push(format!(
            "\"{name}\":{{\"dtype\":\"F32\",\"shape\":[{}],\"data_offsets\":[{start},{end}]}}",
            shape_s.join(",")
        ));
    }
    let mut hdr = format!("{{{}}}", header_entries.join(","));
    while !hdr.len().is_multiple_of(8) {
        hdr.push(' ');
    }
    let mut st = (hdr.len() as u64).to_le_bytes().to_vec();
    st.extend_from_slice(hdr.as_bytes());
    st.extend_from_slice(&data);
    std::fs::write(src.join("model.safetensors"), &st).unwrap();

    // Bundle a DFlash2 companion `draft/` directory alongside the target checkpoint.
    std::fs::write(
        src.join("draft").join("config.json"),
        r#"{"dflash_config":{"block_size":8}}"#,
    )
    .unwrap();
    std::fs::write(src.join("draft").join("model.safetensors"), &st).unwrap();

    // 1. Flag BEFORE positional model + bundled `draft/` must succeed without crashing!
    let out = Command::new(env!("CARGO_BIN_EXE_inferrax"))
        .args([
            "generate",
            "--quant",
            "native",
            src.to_str().unwrap(),
            "t1",
            "2",
        ])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "generate with leading flag + bundled draft/ failed: stdout={} stderr={}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );

    // 2. Prompt starting with `-` after `--` must be parsed as positional prompt, not an unknown flag.
    let dash_out = Command::new(env!("CARGO_BIN_EXE_inferrax"))
        .args([
            "generate",
            src.to_str().unwrap(),
            "--",
            "-not-a-flag",
            "2",
        ])
        .output()
        .unwrap();
    assert!(
        dash_out.status.success(),
        "generate with -- dash prompt failed: stderr={}",
        String::from_utf8_lossy(&dash_out.stderr)
    );

    // 3. Explicit `--draft <dflash2>` on `generate` still returns a clear error.
    let explicit_draft = Command::new(env!("CARGO_BIN_EXE_inferrax"))
        .args([
            "generate",
            src.to_str().unwrap(),
            "--draft",
            src.join("draft").to_str().unwrap(),
            "t1",
            "2",
        ])
        .output()
        .unwrap();
    assert!(!explicit_draft.status.success());
    assert!(
        String::from_utf8_lossy(&explicit_draft.stderr)
            .contains("does not run external DFlash2 drafters"),
        "stderr={}",
        String::from_utf8_lossy(&explicit_draft.stderr)
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn cli_inspect_rejects_rax_with_path_traversal_asset_name() {
    use inferrax::rax::RaxWriter;
    use sha2::{Digest, Sha256};

    let dir = std::env::temp_dir().join(format!("inferrax-cli-evil-rax-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let good = dir.join("good.rax");
    let mut w = RaxWriter::create(&good).unwrap();
    w.add_asset("config.json", br#"{"model_type":"test"}"#).unwrap();
    w.finish().unwrap();

    let raw = std::fs::read(&good).unwrap();
    let hdr_off = u64::from_le_bytes(raw[16..24].try_into().unwrap()) as usize;
    let hdr_len = u64::from_le_bytes(raw[24..32].try_into().unwrap()) as usize;
    let data_off = u64::from_le_bytes(raw[32..40].try_into().unwrap()) as usize;
    let mut hdr_json: serde_json::Value =
        serde_json::from_slice(&raw[hdr_off..hdr_off + hdr_len]).unwrap();
    let orig_asset = hdr_json["assets"]["config.json"].clone();
    hdr_json["assets"] = serde_json::json!({ "../../etc/evil": orig_asset });
    let new_hdr_bytes = serde_json::to_vec(&hdr_json).unwrap();
    let new_data_off = ((128 + new_hdr_bytes.len() + 255) & !255) as u64;
    let payload = &raw[data_off..];
    let new_file_size = new_data_off + payload.len() as u64;
    let mut crafted = vec![0u8; new_data_off as usize];
    crafted[..128].copy_from_slice(&raw[..128]);
    crafted[24..32].copy_from_slice(&(new_hdr_bytes.len() as u64).to_le_bytes());
    crafted[32..40].copy_from_slice(&new_data_off.to_le_bytes());
    crafted[48..56].copy_from_slice(&new_file_size.to_le_bytes());
    let mut hasher = Sha256::new();
    hasher.update(&new_hdr_bytes);
    crafted[64..96].copy_from_slice(&hasher.finalize());
    crafted[128..128 + new_hdr_bytes.len()].copy_from_slice(&new_hdr_bytes);
    crafted.extend_from_slice(payload);

    let evil = dir.join("evil.rax");
    std::fs::write(&evil, &crafted).unwrap();

    let out = Command::new(env!("CARGO_BIN_EXE_inferrax"))
        .args(["inspect", evil.to_str().unwrap(), "--verify"])
        .output()
        .unwrap();
    assert!(!out.status.success(), "inspect must reject traversal asset: {out:?}");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("invalid .rax asset name"), "stderr={stderr}");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn cli_cache_flags_and_status_clear_subcommands_work() {
    use inferrax::cli::{CacheAction, CliCommand, parse_cli_args};
    use inferrax::kv_store::{Fingerprint, KvStore, KvStoreConfig};

    // 1. Parse serve / launch / chat SSD cache flags.
    let serve = parse_cli_args(&[
        "serve".into(),
        "--model".into(),
        "/tmp/m".into(),
        "--prefix-cache-dir".into(),
        "/tmp/kv".into(),
        "--prefix-cache-disk-size".into(),
        "64g".into(),
        "--prefix-cache-entries".into(),
        "0".into(),
        "--prefix-cache-min-tokens".into(),
        "256".into(),
    ])
    .unwrap();
    match serve {
        CliCommand::Serve(a) => {
            assert_eq!(a.prefix_cache_dir, Some(std::path::PathBuf::from("/tmp/kv")));
            assert_eq!(a.prefix_cache_disk_bytes, 64u64 << 30);
            assert_eq!(a.prefix_cache_entries, 0);
            assert_eq!(a.prefix_cache_min_tokens, 256);
        }
        other => panic!("expected Serve, got {other:?}"),
    }

    let serve_no_disk = parse_cli_args(&[
        "--model".into(),
        "/tmp/m".into(),
        "--no-disk-cache".into(),
    ])
    .unwrap();
    match serve_no_disk {
        CliCommand::Serve(a) => assert_eq!(a.prefix_cache_disk_bytes, 0),
        other => panic!("expected Serve, got {other:?}"),
    }

    let chat = parse_cli_args(&[
        "chat".into(),
        "--model".into(),
        "/tmp/m".into(),
        "--prefix-cache-dir".into(),
        "/tmp/kv-chat".into(),
        "--prefix-cache-disk-gb".into(),
        "16".into(),
    ])
    .unwrap();
    match chat {
        CliCommand::Chat(a) => {
            assert_eq!(a.prefix_cache_dir, Some(std::path::PathBuf::from("/tmp/kv-chat")));
            assert_eq!(a.prefix_cache_disk_bytes, 16u64 << 30);
        }
        other => panic!("expected Chat, got {other:?}"),
    }

    let c_status = parse_cli_args(&[
        "cache".into(),
        "status".into(),
        "--dir".into(),
        "/tmp/kv".into(),
    ])
    .unwrap();
    match c_status {
        CliCommand::Cache(c) => {
            assert_eq!(c.action, CacheAction::Status);
            assert_eq!(c.dir, Some(std::path::PathBuf::from("/tmp/kv")));
        }
        other => panic!("expected Cache, got {other:?}"),
    }

    // 2. End-to-end binary execution of `inferrax cache status` and `inferrax cache clear`.
    let dir = std::env::temp_dir().join(format!("inferrax-cli-cache-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    {
        let mut cfg = KvStoreConfig::new(dir.clone(), 1 << 30);
        cfg.label = "demo-model".into();
        let store = KvStore::open(cfg, Fingerprint::from_material(b"cli-test")).unwrap();
        assert!(store.submit(
            vec![1, 2, 3, 4],
            Vec::new(),
            1,
            b"m".to_vec(),
            Box::new(vec![vec![42u8; 256]]),
            false
        ));
        store.flush();
    }

    let help = Command::new(env!("CARGO_BIN_EXE_inferrax"))
        .args(["cache", "--help"])
        .output()
        .unwrap();
    assert!(help.status.success(), "cache --help failed: {help:?}");

    let st = Command::new(env!("CARGO_BIN_EXE_inferrax"))
        .args(["cache", "status", "--dir", dir.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(st.status.success(), "cache status failed: {st:?}");
    let out = String::from_utf8_lossy(&st.stdout);
    assert!(out.contains("entries=1") && out.contains("demo-model"), "stdout={out}");

    let cl = Command::new(env!("CARGO_BIN_EXE_inferrax"))
        .args(["cache", "clear", "--dir", dir.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(cl.status.success(), "cache clear failed: {cl:?}");
    let out = String::from_utf8_lossy(&cl.stdout);
    assert!(out.contains("files=1"), "stdout={out}");

    let st2 = Command::new(env!("CARGO_BIN_EXE_inferrax"))
        .args(["cache", "status", "--dir", dir.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(st2.status.success());
    let out2 = String::from_utf8_lossy(&st2.stdout);
    assert!(out2.contains("entries=0"), "stdout={out2}");

    // 3. `--prefix-cache-disk-gb` handles surrounding whitespace and rejects empty value cleanly.
    let spaced = parse_cli_args(&[
        "serve".into(),
        "--model".into(),
        "/tmp/m".into(),
        "--prefix-cache-disk-gb".into(),
        " 16g ".into(),
    ])
    .unwrap();
    match spaced {
        CliCommand::Serve(a) => assert_eq!(a.prefix_cache_disk_bytes, 16u64 << 30),
        other => panic!("expected Serve, got {other:?}"),
    }
    let spaced_bare = parse_cli_args(&[
        "chat".into(),
        "--model".into(),
        "/tmp/m".into(),
        "--prefix-cache-disk-gb".into(),
        " 8 ".into(),
    ])
    .unwrap();
    match spaced_bare {
        CliCommand::Chat(a) => assert_eq!(a.prefix_cache_disk_bytes, 8u64 << 30),
        other => panic!("expected Chat, got {other:?}"),
    }
    assert!(parse_cli_args(&[
        "serve".into(),
        "--model".into(),
        "/tmp/m".into(),
        "--prefix-cache-disk-gb".into(),
        "   ".into(),
    ])
    .is_err());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn cli_chat_graceful_sigterm_drains_ssd_cache_and_persists_system_checkpoints() {
    use std::io::{Read, Write};
    use std::process::Stdio;

    let dir = std::env::temp_dir().join(format!("inferrax-cli-chat-sigterm-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let src = dir.join("model");
    let cache_dir = dir.join("kv-cache");
    std::fs::create_dir_all(&src).unwrap();

    let hidden = 64usize;
    let vocab = 64usize;
    std::fs::write(
        src.join("config.json"),
        format!(
            r#"{{"model_type":"qwen3_next","num_hidden_layers":1,"hidden_size":{hidden},"linear_num_key_heads":2,"linear_num_value_heads":2,"linear_key_head_dim":32,"linear_value_head_dim":32,"linear_conv_kernel_dim":2,"vocab_size":{vocab},"max_position_embeddings":64,"layer_types":["linear_attention"],"tie_word_embeddings":false,"rms_norm_eps":1e-6}}"#
        ),
    )
    .unwrap();
    let mut tok_vocab = String::from("{");
    for i in 0..vocab - 2 {
        if i > 0 {
            tok_vocab.push(',');
        }
        tok_vocab.push_str(&format!("\"t{i}\":{i}"));
    }
    tok_vocab.push_str(&format!(",\"<|im_start|>\":{},\"<|im_end|>\":{}}}", vocab - 2, vocab - 1));
    std::fs::write(
        src.join("tokenizer.json"),
        format!(
            r###"{{"version":"1.0","truncation":null,"padding":null,"added_tokens":[{{"id":{},"content":"<|im_start|>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}},{{"id":{},"content":"<|im_end|>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}}],"normalizer":null,"pre_tokenizer":{{"type":"Whitespace"}},"post_processor":null,"decoder":{{"type":"WordPiece","prefix":"##","cleanup":false}},"model":{{"type":"WordLevel","vocab":{tok_vocab},"unk_token":"t0"}}}}"###,
            vocab - 2,
            vocab - 1
        ),
    )
    .unwrap();
    let specs: Vec<(&str, Vec<usize>, f32)> = vec![
        ("model.embed_tokens.weight", vec![vocab, hidden], 0.01),
        ("model.layers.0.input_layernorm.weight", vec![hidden], 1.0),
        ("model.layers.0.post_attention_layernorm.weight", vec![hidden], 1.0),
        ("model.layers.0.linear_attn.in_proj_qkvz.weight", vec![256, hidden], 0.01),
        ("model.layers.0.linear_attn.in_proj_ba.weight", vec![4, hidden], 0.01),
        ("model.layers.0.linear_attn.conv1d.weight", vec![192, 1, 2], 0.01),
        ("model.layers.0.linear_attn.A_log", vec![2], 0.0),
        ("model.layers.0.linear_attn.dt_bias", vec![2], 0.0),
        ("model.layers.0.linear_attn.norm.weight", vec![32], 1.0),
        ("model.layers.0.linear_attn.out_proj.weight", vec![hidden, hidden], 0.01),
        ("model.layers.0.mlp.gate_proj.weight", vec![hidden, hidden], 0.01),
        ("model.layers.0.mlp.up_proj.weight", vec![hidden, hidden], 0.01),
        ("model.layers.0.mlp.down_proj.weight", vec![hidden, hidden], 0.01),
        ("model.norm.weight", vec![hidden], 1.0),
        ("lm_head.weight", vec![vocab, hidden], 0.01),
    ];
    let mut data = Vec::new();
    let mut header_entries = Vec::new();
    for (name, shape, val) in &specs {
        let count: usize = shape.iter().product();
        let start = data.len();
        for _ in 0..count {
            data.extend_from_slice(&val.to_le_bytes());
        }
        let end = data.len();
        let shape_s: Vec<String> = shape.iter().map(|d| d.to_string()).collect();
        header_entries.push(format!(
            "\"{name}\":{{\"dtype\":\"F32\",\"shape\":[{}],\"data_offsets\":[{start},{end}]}}",
            shape_s.join(",")
        ));
    }
    let mut hdr = format!("{{{}}}", header_entries.join(","));
    while !hdr.len().is_multiple_of(8) {
        hdr.push(' ');
    }
    let mut st = (hdr.len() as u64).to_le_bytes().to_vec();
    st.extend_from_slice(hdr.as_bytes());
    st.extend_from_slice(&data);
    std::fs::write(src.join("model.safetensors"), &st).unwrap();

    let mut child = Command::new(env!("CARGO_BIN_EXE_inferrax"))
        .args([
            "chat",
            "--model",
            src.to_str().unwrap(),
            "--system",
            "t2 t3 t4 t5",
            "--max-tokens",
            "2",
            "--prefix-cache-entries",
            "0",
            "--prefix-cache-dir",
            cache_dir.to_str().unwrap(),
            "--prefix-cache-min-tokens",
            "1",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();

    // Send 1 user turn while keeping stdin OPEN so `chat` blocks waiting for Turn 2!
    let mut stdin = child.stdin.take().unwrap();
    let mut stdout = child.stdout.take().unwrap();
    let mut stderr = child.stderr.take().unwrap();
    let err_reader = std::thread::spawn(move || {
        let mut s = String::new();
        let _ = stderr.read_to_string(&mut s);
        s
    });
    stdin.write_all(b"t6 t7\n").unwrap();
    stdin.flush().unwrap();

    // Wait until Turn 1 prints output to stdout (blocking read of first bytes).
    let (tx, rx) = std::sync::mpsc::channel();
    let reader = std::thread::spawn(move || {
        let mut buf = [0u8; 1024];
        let mut got = Vec::new();
        loop {
            match stdout.read(&mut buf) {
                Ok(0) | Err(_) => break,
                Ok(n) => {
                    got.extend_from_slice(&buf[..n]);
                    let _ = tx.send(got.len());
                }
            }
        }
        got
    });
    if let Err(e) = rx.recv_timeout(std::time::Duration::from_secs(20)) {
        let _ = child.kill();
        let _ = child.wait();
        drop(stdin);
        let err_txt = err_reader.join().unwrap_or_default();
        panic!("chat did not emit Turn 1 output ({e:?}); stderr={err_txt}");
    }
    // Give the turn loop a moment to finish printing and enter the Turn 2 stdin read.
    std::thread::sleep(std::time::Duration::from_millis(200));

    // Send SIGTERM while `chat` is blocked waiting on open stdin!
    #[cfg(unix)]
    {
        unsafe extern "C" {
            fn kill(pid: i32, sig: i32) -> i32;
        }
        unsafe {
            assert_eq!(kill(child.id() as i32, 15), 0);
        }
    }

    let status = child.wait().unwrap();
    drop(stdin);
    let _ = reader.join();
    let err_txt = err_reader.join().unwrap_or_default();
    assert!(
        status.success(),
        "chat must exit cleanly on SIGTERM after draining SSD cache, got {status:?}; stderr={err_txt}"
    );

    // Verify SSD cache drained cleanly: >= 2 valid snapshots (system checkpoint + prompt/turn)
    // and ZERO orphan `.tmp.*` files left behind!
    let sums = inferrax::kv_store::summarize_dir(&cache_dir);
    assert_eq!(sums.len(), 1, "expected 1 model in SSD cache after SIGTERM drain: {sums:?}");
    assert!(
        sums[0].entries >= 2,
        "expected system checkpoint + prompt/turn snapshots persisted in chat: {sums:?}"
    );
    for sub in std::fs::read_dir(&cache_dir).unwrap().flatten() {
        for f in std::fs::read_dir(sub.path()).unwrap().flatten() {
            let name = f.file_name().to_string_lossy().into_owned();
            assert!(!name.starts_with(".tmp."), "orphan temp file left after graceful SIGTERM: {name}");
        }
    }

    let _ = std::fs::remove_dir_all(&dir);
}
