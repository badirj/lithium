//! An application may ask from several threads at once, for example while it loads two models.

use lithium_backend::Backend;
use lithium_llama::LlamaBackend;

#[test]
fn several_threads_may_ask_for_the_capabilities() {
    let expected = LlamaBackend::new().capabilities().build;
    assert!(!expected.is_empty());
    std::thread::scope(|scope| {
        for _ in 0..8 {
            scope.spawn(|| {
                for _ in 0..5_000 {
                    assert_eq!(LlamaBackend::new().capabilities().build, expected);
                }
            });
        }
    });
}
