export class WorkerCommandError extends Error {}

type WorkerReply<Result> =
  | { type: "done"; id: number; result: Result }
  | { type: "error"; id: number; detail: string };

export class WorkerSession<
  Command,
  Result = void,
  Event extends { type: string } = never,
> {
  private sequence = 0;
  private pending = new Map<
    number,
    { resolve: (value: Result) => void; reject: (error: Error) => void }
  >();
  private closed = false;
  private worker: Worker;

  constructor(
    worker: Worker,
    notify: (event: Event) => void = () => {},
    failed: (error: Error) => void = () => {},
  ) {
    this.worker = worker;
    worker.onmessage = ({ data }) => {
      const message = data as WorkerReply<Result> | Event;
      if (message.type === "done" || message.type === "error") {
        const reply = message as WorkerReply<Result>;
        const call = this.pending.get(reply.id);
        this.pending.delete(reply.id);
        if (reply.type === "done") call?.resolve(reply.result);
        else call?.reject(new WorkerCommandError(reply.detail));
      } else {
        notify(message as Event);
      }
    };
    const fail = (error: Error) => {
      this.close(error);
      failed(error);
    };
    worker.onerror = (event) => {
      fail(new Error(event.message || "Recognition worker stopped"));
    };
    worker.onmessageerror = () => {
      fail(new Error("Recognition worker could not read a message"));
    };
  }

  send(command: Command, transfer: Transferable[] = []) {
    if (this.closed)
      return Promise.reject(new Error("Recognition worker is closed"));
    const id = ++this.sequence;
    return new Promise<Result>((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      try {
        this.worker.postMessage({ ...command, id }, transfer);
      } catch (error) {
        this.pending.delete(id);
        reject(error);
      }
    });
  }

  close(error = new Error("Recognition ended")) {
    if (this.closed) return;
    this.closed = true;
    this.worker.terminate();
    for (const pending of this.pending.values()) pending.reject(error);
    this.pending.clear();
  }
}

export function listenForWorkerCommands<Command, Result>(
  run: (command: Command) => Promise<Result>,
) {
  const scope = globalThis as unknown as {
    onmessage: (event: MessageEvent<Command & { id: number }>) => void;
    postMessage: (reply: WorkerReply<Result>) => void;
  };
  let commands = Promise.resolve();
  scope.onmessage = ({ data }) => {
    commands = commands.then(async () => {
      try {
        const result = await run(data);
        scope.postMessage({ type: "done", id: data.id, result });
      } catch (error) {
        scope.postMessage({
          type: "error",
          id: data.id,
          detail: error instanceof Error ? error.message : String(error),
        });
      }
    });
  };
}
