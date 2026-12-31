fn main() {
    #[cfg(not(target_os = "android"))]
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info")).init();

    #[cfg(not(target_os = "android"))]
    {
        let args: Vec<String> = std::env::args().collect();
        if let Some(idx) = args.iter().position(|a| a == "--capture") {
            let out_dir = args.get(idx + 1).map(|s| s.as_str()).unwrap_or("proof_captures");
            if let Err(e) = aetheria_app::capture_proof_pack(out_dir) {
                eprintln!("Capture failed: {e}");
                std::process::exit(1);
            }
            return;
        }
    }

    let event_loop = winit::event_loop::EventLoop::new().expect("Failed to create EventLoop");
    aetheria_app::run_event_loop(event_loop);
}
