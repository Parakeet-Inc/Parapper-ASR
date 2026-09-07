use std::{
    io::{ErrorKind, Read, Write},
    net::{TcpListener, TcpStream},
    sync::{Arc, mpsc},
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

type RequestHandler = dyn Fn(&str, usize) -> String + Send + Sync;

pub(crate) struct MockHttpServer {
    port: u16,
    requests: mpsc::Receiver<String>,
    handle: JoinHandle<()>,
}

#[derive(Debug)]
pub(crate) struct TimedHttpRequest {
    pub(crate) received_at: Instant,
    pub(crate) raw: String,
}

pub(crate) struct TimedMockHttpServer {
    port: u16,
    requests: mpsc::Receiver<TimedHttpRequest>,
    handle: JoinHandle<()>,
}

impl MockHttpServer {
    pub(crate) fn start<H>(request_count: usize, handler: H) -> Self
    where
        H: Fn(&str, usize) -> String + Send + Sync + 'static,
    {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let (request_sender, requests) = mpsc::channel();
        let handler: Arc<RequestHandler> = Arc::new(handler);
        let handle = thread::spawn(move || {
            let mut workers = Vec::new();
            for index in 0..request_count {
                let (mut stream, _) = listener.accept().unwrap();
                let request = read_request(&mut stream);
                request_sender.send(request.clone()).unwrap();
                let handler = handler.clone();
                workers.push(thread::spawn(move || {
                    let response = handler(&request, index);
                    stream.write_all(response.as_bytes()).unwrap();
                }));
            }
            for worker in workers {
                worker.join().unwrap();
            }
        });
        Self {
            port,
            requests,
            handle,
        }
    }

    pub(crate) fn start_until_idle<H>(idle_timeout: Duration, handler: H) -> Self
    where
        H: Fn(&str, usize) -> String + Send + Sync + 'static,
    {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let port = listener.local_addr().unwrap().port();
        let (request_sender, requests) = mpsc::channel();
        let handler: Arc<RequestHandler> = Arc::new(handler);
        let handle = thread::spawn(move || {
            let mut workers = Vec::new();
            let mut index = 0;
            let mut deadline = None;
            loop {
                if deadline.is_some_and(|deadline| Instant::now() >= deadline) {
                    break;
                }
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        let request = read_request(&mut stream);
                        request_sender.send(request.clone()).unwrap();
                        let handler = handler.clone();
                        workers.push(thread::spawn(move || {
                            let response = handler(&request, index);
                            stream.write_all(response.as_bytes()).unwrap();
                        }));
                        index += 1;
                        deadline = Some(Instant::now() + idle_timeout);
                    }
                    Err(err) if err.kind() == ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(5));
                    }
                    Err(err) => panic!("mock server accept failed: {err}"),
                }
            }
            for worker in workers {
                worker.join().unwrap();
            }
        });
        Self {
            port,
            requests,
            handle,
        }
    }

    pub(crate) fn port(&self) -> u16 {
        self.port
    }

    pub(crate) fn recv_request(&self) -> String {
        self.requests.recv_timeout(Duration::from_secs(1)).unwrap()
    }

    pub(crate) fn try_recv_request(&self, timeout: Duration) -> Option<String> {
        self.requests.recv_timeout(timeout).ok()
    }

    pub(crate) fn join(self) {
        self.handle.join().unwrap();
    }
}

impl TimedMockHttpServer {
    pub(crate) fn start<H>(request_count: usize, handler: H) -> Self
    where
        H: Fn(&str, usize) -> String + Send + Sync + 'static,
    {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let (request_sender, requests) = mpsc::channel();
        let handler: Arc<RequestHandler> = Arc::new(handler);
        let handle = thread::spawn(move || {
            let mut workers = Vec::new();
            for index in 0..request_count {
                let (mut stream, _) = listener.accept().unwrap();
                let request = read_request(&mut stream);
                request_sender
                    .send(TimedHttpRequest {
                        received_at: Instant::now(),
                        raw: request.clone(),
                    })
                    .unwrap();
                let handler = handler.clone();
                workers.push(thread::spawn(move || {
                    let response = handler(&request, index);
                    stream.write_all(response.as_bytes()).unwrap();
                }));
            }
            for worker in workers {
                worker.join().unwrap();
            }
        });
        Self {
            port,
            requests,
            handle,
        }
    }

    pub(crate) fn start_until_idle<H>(idle_timeout: Duration, handler: H) -> Self
    where
        H: Fn(&str, usize) -> String + Send + Sync + 'static,
    {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let port = listener.local_addr().unwrap().port();
        let (request_sender, requests) = mpsc::channel();
        let handler: Arc<RequestHandler> = Arc::new(handler);
        let handle = thread::spawn(move || {
            let mut workers = Vec::new();
            let mut index = 0;
            let mut deadline = None;
            loop {
                if deadline.is_some_and(|deadline| Instant::now() >= deadline) {
                    break;
                }
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        let request = read_request(&mut stream);
                        request_sender
                            .send(TimedHttpRequest {
                                received_at: Instant::now(),
                                raw: request.clone(),
                            })
                            .unwrap();
                        let handler = handler.clone();
                        workers.push(thread::spawn(move || {
                            let response = handler(&request, index);
                            stream.write_all(response.as_bytes()).unwrap();
                        }));
                        index += 1;
                        deadline = Some(Instant::now() + idle_timeout);
                    }
                    Err(err) if err.kind() == ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(5));
                    }
                    Err(err) => panic!("timed mock server accept failed: {err}"),
                }
            }
            for worker in workers {
                worker.join().unwrap();
            }
        });
        Self {
            port,
            requests,
            handle,
        }
    }

    pub(crate) fn port(&self) -> u16 {
        self.port
    }

    pub(crate) fn recv_request(&self) -> TimedHttpRequest {
        self.requests.recv_timeout(Duration::from_secs(1)).unwrap()
    }

    pub(crate) fn try_recv_request(&self, timeout: Duration) -> Option<TimedHttpRequest> {
        self.requests.recv_timeout(timeout).ok()
    }

    pub(crate) fn join(self) {
        self.handle.join().unwrap();
    }
}

// Requests are recorded in TCP accept order, independently of handler scheduling.
// Every test client here sends a known-length body; chunked encoding is rejected.
fn read_request(stream: &mut TcpStream) -> String {
    stream.set_nonblocking(false).unwrap();
    stream
        .set_read_timeout(Some(Duration::from_secs(5)))
        .unwrap();
    let mut bytes = Vec::new();
    let mut buffer = [0_u8; 4096];
    loop {
        if let Some(header_end) = bytes.windows(4).position(|part| part == b"\r\n\r\n") {
            let headers = std::str::from_utf8(&bytes[..header_end]).unwrap();
            let mut content_length = 0;
            for line in headers.lines().skip(1) {
                if let Some((name, value)) = line.split_once(':') {
                    assert!(
                        !name.eq_ignore_ascii_case("transfer-encoding"),
                        "mock does not support transfer encoding"
                    );
                    if name.eq_ignore_ascii_case("content-length") {
                        content_length = value.trim().parse::<usize>().unwrap();
                    }
                }
            }
            let request_end = header_end + 4 + content_length;
            if bytes.len() >= request_end {
                return String::from_utf8(bytes[..request_end].to_vec()).unwrap();
            }
        }
        let len = stream
            .read(&mut buffer)
            .expect("complete HTTP request within timeout");
        assert_ne!(len, 0, "connection closed before complete HTTP request");
        bytes.extend_from_slice(&buffer[..len]);
    }
}

pub(crate) fn json_response(body: &str) -> String {
    format!(
        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )
}

pub(crate) fn text_response(body: &str) -> String {
    format!(
        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )
}

pub(crate) fn request_id_from_plugin_request(request: &str) -> &str {
    let id_start = request
        .find(r#""id":""#)
        .map(|index| index + r#""id":""#.len())
        .expect("plugin request should contain id");
    let id_end = request[id_start..]
        .find('"')
        .map(|index| id_start + index)
        .expect("plugin request id should be terminated");
    &request[id_start..id_end]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fragmented_requests_are_complete_and_recorded_in_connection_order() {
        let server = MockHttpServer::start_until_idle(Duration::from_millis(100), |_, _| {
            json_response("{}")
        });
        let mut first = TcpStream::connect(("127.0.0.1", server.port())).unwrap();
        let body = "あ".repeat(2000);
        let headers = format!(
            "POST /api/input HTTP/1.1\r\nContent-Length: {}\r\n\r\n",
            body.len()
        );
        first.write_all(headers.as_bytes()).unwrap();
        // A complete header is not a complete HTTP request. Do not publish it yet.
        assert_eq!(server.try_recv_request(Duration::from_millis(50)), None);
        let mut second = TcpStream::connect(("127.0.0.1", server.port())).unwrap();
        let next = "POST /api/input HTTP/1.1\r\nContent-Length: 4\r\n\r\nnext";
        second.write_all(next.as_bytes()).unwrap();
        assert_eq!(server.try_recv_request(Duration::from_millis(50)), None);
        for chunk in body.as_bytes().chunks(137) {
            first.write_all(chunk).unwrap();
        }
        assert_eq!(server.recv_request(), format!("{headers}{body}"));
        assert_eq!(server.recv_request(), next);
        assert_eq!(server.try_recv_request(Duration::from_millis(200)), None);
        server.join();
    }
}
