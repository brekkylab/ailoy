//! The last argument a JavaScript function gets: an `AbortSignal`, aborted when the turn that called
//! it is stopped before the function is done, and for a tool or a hook the way to end that turn.

use std::sync::{Arc, Mutex};

use ailoy::tool::Turn;
use napi::{
    Env, Status,
    bindgen_prelude::{Function, JsObjectValue, Object, ToNapiValue, Unknown},
    sys,
    threadsafe_function::{ThreadsafeFunction, ThreadsafeFunctionCallMode},
};

type AbortFn = ThreadsafeFunction<(), Unknown<'static>, (), Status, false, true>;

/// Where a call's `AbortController` is. It can only be made on the JavaScript thread, once the call
/// gets there.
enum State {
    Unmade,
    Made(AbortFn),
    Over { aborted: bool },
}

/// The last argument of a JavaScript function called during a turn: `{ signal }`, and an `endTurn`
/// when it is given the turn.
pub struct CallOptions {
    state: Arc<Mutex<State>>,
    turn: Option<Turn>,
}

/// Aborts the signal of the [`CallOptions`] it was made with, when dropped before
/// [`done`](Self::done).
pub struct Abort(Arc<Mutex<State>>);

pub fn call_options(turn: Option<Turn>) -> (CallOptions, Abort) {
    let state = Arc::new(Mutex::new(State::Unmade));
    let abort = Abort(state.clone());
    (CallOptions { state, turn }, abort)
}

impl Abort {
    pub fn done(&self) {
        *self.0.lock().unwrap() = State::Over { aborted: false };
    }
}

impl Drop for Abort {
    fn drop(&mut self) {
        let mut state = self.0.lock().unwrap();
        match &*state {
            State::Over { .. } => return,
            State::Unmade => {}
            State::Made(abort) => {
                abort.call((), ThreadsafeFunctionCallMode::NonBlocking);
            }
        }
        *state = State::Over { aborted: true };
    }
}

impl ToNapiValue for CallOptions {
    unsafe fn to_napi_value(env: sys::napi_env, val: Self) -> napi::Result<sys::napi_value> {
        let env = Env::from_raw(env);
        let controller: Function<(), Unknown> =
            env.get_global()?.get_named_property("AbortController")?;
        let controller: Object = unsafe { controller.new_instance(())?.cast()? };
        let abort: Function<(), Unknown> = controller.get_named_property("abort")?;
        let abort = abort.bind(controller)?;

        let mut options = Object::new(&env)?;
        options.set_named_property(
            "signal",
            controller.get_named_property::<Unknown>("signal")?,
        )?;
        if let Some(turn) = val.turn {
            let end = env.create_function_from_closure("endTurn", move |_| {
                turn.end();
                Ok(())
            })?;
            options.set_named_property::<Function<(), ()>>("endTurn", end)?;
        }
        let mut state = val.state.lock().unwrap();
        match *state {
            State::Unmade => {
                let abort = abort.build_threadsafe_function().weak::<true>().build()?;
                *state = State::Made(abort);
            }
            State::Over { aborted: true } => {
                abort.call(())?;
            }
            _ => {}
        }
        unsafe { Object::to_napi_value(env.raw(), options) }
    }
}
