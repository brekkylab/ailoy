//! How ailoy's failures arrive in Python.
//!
//! `AiloyError` for everything ailoy itself reports (an unserved model, an unregistered tool,
//! an API error). What a callable of the program's raised, where that ends the turn or the build,
//! arrives as it was raised. A sandbox's failures are raised as the `virtx` package's own `VirtxError`,
//! with the same `status`, as one from `Sandbox.exec` or `Client.read_file` is.

use pyo3::{
    create_exception,
    exceptions::{PyException, PyStopAsyncIteration, PyStopIteration, asyncio::CancelledError},
    prelude::*,
};

create_exception!(ailoy, AiloyError, PyException);

pub fn anyhow(error: anyhow::Error) -> PyErr {
    match error.downcast::<virtx::Error>() {
        Ok(error) => virtx(error),
        Err(error) => python(error),
    }
}

/// An error a Python callable raised as it was raised, and any other as `AiloyError`.
fn python(error: anyhow::Error) -> PyErr {
    let whole = format!("{error:#}");
    match error.downcast::<PyErr>() {
        Ok(raised) if !Python::attach(|py| misread(py, &raised)) => raised,
        _ => AiloyError::new_err(whole),
    }
}

/// Whether `raised` would be taken for something else: for the turn being over by the `async for` it
/// came out of, or for that loop's own task being cancelled.
fn misread(py: Python<'_>, raised: &PyErr) -> bool {
    raised.is_instance_of::<PyStopAsyncIteration>(py)
        || raised.is_instance_of::<PyStopIteration>(py)
        || raised.is_instance_of::<CancelledError>(py)
}

/// As the `virtx` package raises it: `VirtxError` with the message and the server's `status`.
pub fn virtx(error: virtx::Error) -> PyErr {
    Python::attach(|py| {
        let raised = py
            .import("virtx")?
            .getattr("VirtxError")?
            .call1((error.to_string(), error.status()))?;
        Ok::<_, PyErr>(PyErr::from_value(raised))
    })
    .unwrap_or_else(|e| e)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("AiloyError", m.py().get_type::<AiloyError>())?;
    Ok(())
}
