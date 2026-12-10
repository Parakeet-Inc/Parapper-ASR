mod codec;

pub(super) use codec::{chat_completion_response, openai_error_response};

#[cfg(test)]
mod tests;
