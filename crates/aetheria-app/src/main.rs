fn main() {
    #[cfg(not(target_os = "android"))]
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info")).init();

    let event_loop = winit::event_loop::EventLoop::new().expect("Failed to create EventLoop");
    aetheria_app::run_event_loop(event_loop);
}
