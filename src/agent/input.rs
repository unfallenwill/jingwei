use std::sync::{Arc, Mutex};

// A run only reads input at request boundaries. Sending and finishing must
// share a single lock so a successful send cannot race an empty-queue exit.
type Inbox = Arc<Mutex<Option<Vec<String>>>>;

#[derive(Clone)]
pub struct InputSender(Inbox);

pub struct InputReceiver(Inbox);

/// Create a fresh input channel for one run.
pub fn input_channel() -> (InputSender, InputReceiver) {
    let inbox = Arc::new(Mutex::new(Some(Vec::new())));
    (InputSender(inbox.clone()), InputReceiver(inbox))
}

impl InputSender {
    /// Queue a message, or return it if the run has stopped accepting input.
    pub fn send(&self, input: String) -> Result<(), String> {
        match self.0.lock().unwrap().as_mut() {
            Some(queue) => {
                queue.push(input);
                Ok(())
            }
            None => Err(input),
        }
    }
}

impl InputReceiver {
    pub(super) fn drain(&self) -> Vec<String> {
        self.0
            .lock()
            .unwrap()
            .as_mut()
            .map(std::mem::take)
            .unwrap_or_default()
    }

    pub(super) fn close_if_empty(&self) -> bool {
        let mut inbox = self.0.lock().unwrap();
        if inbox.as_ref().is_some_and(|q| !q.is_empty()) {
            return false;
        }
        *inbox = None;
        true
    }
}

impl Drop for InputReceiver {
    fn drop(&mut self) {
        // Also close on cancellation, failure or a dropped run future.
        *self.0.lock().unwrap() = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sends_before_close_are_consumed_in_order_and_late_sends_are_rejected() {
        let (tx, rx) = input_channel();
        tx.send("first".into()).unwrap();
        tx.clone().send("second".into()).unwrap();
        assert!(!rx.close_if_empty());
        assert_eq!(rx.drain(), ["first", "second"]);
        assert!(rx.close_if_empty());
        assert_eq!(tx.send("late".into()).unwrap_err(), "late");

        let (tx, rx) = input_channel();
        drop(rx);
        assert!(tx.send("late".into()).is_err());
    }

    #[test]
    fn racing_send_either_prevents_close_or_returns_the_message() {
        let (tx, rx) = input_channel();
        let barrier = std::sync::Barrier::new(2);
        std::thread::scope(|scope| {
            let send = scope.spawn(|| {
                barrier.wait();
                tx.send("last".into())
            });
            barrier.wait();
            if rx.close_if_empty() {
                assert_eq!(send.join().unwrap().unwrap_err(), "last");
            } else {
                send.join().unwrap().unwrap();
                assert_eq!(rx.drain(), ["last"]);
            }
        });
    }
}
