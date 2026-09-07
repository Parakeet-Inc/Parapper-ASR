/** Coalesce one profile's drag changes, including the last value, at 10 fps. */
export const createVolumeUpdates = (
  initial: number,
  send: (value: number) => void,
) => {
  let sent = initial;
  let latest = initial;
  let timer: ReturnType<typeof setTimeout> | undefined;
  return {
    push(value: number) {
      latest = value;
      if (timer !== undefined || latest === sent) return;
      timer = setTimeout(() => {
        timer = undefined;
        if (latest === sent) return;
        sent = latest;
        send(latest);
      }, 100);
    },
    sync(value: number) {
      if (timer !== undefined) return false;
      sent = value;
      latest = value;
      return true;
    },
    cancel() {
      clearTimeout(timer);
      timer = undefined;
    },
  };
};
