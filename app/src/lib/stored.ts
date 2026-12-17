// What a screen keeps in the browser between sessions, per project (keys end in its root):
// a convenience only, so without storage each starts from its defaults.

/** The network last chosen for a new set. */
export const CHECKPOINT_KEY = "zephyr.checkpoint:";
/** The folder videos last came from, per path. */
export const FOLDER_KEY = { measure: "zephyr.videos:", train: "zephyr.train-videos:" } as const;

export function stored(key: string): string | null {
  try {
    return localStorage.getItem(key);
  } catch {
    return null;
  }
}

export function store(key: string, value: string) {
  try {
    localStorage.setItem(key, value);
  } catch {
    // Without storage the screen just starts from the defaults next time.
  }
}
