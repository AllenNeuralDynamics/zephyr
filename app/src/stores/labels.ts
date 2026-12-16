// The Train path's Labels step: the client's side of the server's draft. Owned by the
// Labels screen (components/labels/); add its state here, not to store.ts.
import { create } from "zustand";

export type LabelsState = {
  /** The key of the video the Labels screen shows. */
  videoKey: string | null;
};

export const useLabels = create<LabelsState>()(() => ({ videoKey: null }));
