// The clip list editor's text area: CodeMirror 6 with TOML highlighting, in the app's
// colours. Loaded on demand (`React.lazy` in ListEditor), so it is a chunk of its own.
import { defaultKeymap, history, historyKeymap } from "@codemirror/commands";
import { bracketMatching, HighlightStyle, StreamLanguage, syntaxHighlighting } from "@codemirror/language";
import { toml } from "@codemirror/legacy-modes/mode/toml";
import { Compartment, EditorState, RangeSet, StateEffect, StateField } from "@codemirror/state";
import {
  Decoration,
  type DecorationSet,
  drawSelection,
  EditorView,
  GutterMarker,
  gutterLineClass,
  highlightActiveLine,
  highlightActiveLineGutter,
  keymap,
  lineNumbers,
} from "@codemirror/view";
import { tags } from "@lezer/highlight";
import { useEffect, useRef } from "react";
import { alpha, THEME } from "@/lib/theme";

const BG = THEME.bg;
const PANEL = THEME.panel;
const RAISE = THEME.raise;
const LINE = THEME.line;
const TEXT = THEME.text;
const DIM = THEME.dim;
const FAINT = THEME.faint;
const ACCENT = THEME.accent;
const GOOD = THEME.good;
const WARN = THEME.warn;
const POOR = THEME.poor;
const MONO = "'IBM Plex Mono', ui-monospace, monospace";

/** The legacy TOML mode, with table headers (`[preprocess]`, `[[clip]]`) told apart from `true` and dates. */
const tomlLanguage = StreamLanguage.define<unknown>({
  ...toml,
  token(stream, state) {
    const start = stream.pos;
    const style = toml.token(stream, state);
    return style === "atom" && stream.string.charAt(start) === "[" ? "heading" : style;
  },
});

const highlight = HighlightStyle.define([
  { tag: tags.heading, color: ACCENT, fontWeight: "600" },
  { tag: tags.propertyName, color: TEXT },
  { tag: tags.string, color: GOOD },
  { tag: [tags.number, tags.atom, tags.bool], color: WARN },
  { tag: tags.comment, color: DIM, fontStyle: "italic" },
  { tag: tags.bracket, color: DIM },
]);

const theme = EditorView.theme(
  {
    "&": { height: "100%", backgroundColor: BG, color: TEXT, fontSize: "12px" },
    "&.cm-focused": { outline: "none" },
    ".cm-scroller": { fontFamily: MONO, lineHeight: "1.5", fontVariantNumeric: "tabular-nums" },
    ".cm-content": { padding: "8px 0", caretColor: ACCENT },
    ".cm-line": { padding: "0 10px 0 6px" },
    ".cm-cursor, .cm-dropCursor": { borderLeftColor: ACCENT, borderLeftWidth: "1.5px" },
    "&.cm-focused > .cm-scroller > .cm-selectionLayer .cm-selectionBackground, .cm-selectionBackground, ::selection": {
      backgroundColor: alpha(THEME.accent, 0.24),
    },
    ".cm-activeLine": { backgroundColor: alpha(THEME.raise, 0.55) },
    ".cm-gutters": { backgroundColor: PANEL, color: FAINT, border: "none", borderRight: `1px solid ${LINE}` },
    ".cm-lineNumbers .cm-gutterElement": { padding: "0 8px 0 10px", minWidth: "34px" },
    ".cm-activeLineGutter": { backgroundColor: RAISE, color: DIM },
    ".cm-matchingBracket": { backgroundColor: alpha(THEME.accent, 0.18), outline: "none" },
    ".cm-errorLine": { backgroundColor: alpha(THEME.poor, 0.14) },
    ".cm-gutterElement.cm-errorGutter": { color: POOR, backgroundColor: alpha(THEME.poor, 0.14) },
  },
  { dark: true },
);

/** Mark one line (1-based) as the loader's error, or none. */
const setErrorLine = StateEffect.define<number | null>();
const errorGutter = new (class extends GutterMarker {
  override elementClass = "cm-errorGutter";
})();
const errorDecoration = Decoration.line({ class: "cm-errorLine", attributes: { "data-error-line": "" } });

/** The marked line's start, kept where it is through edits (null: none). */
const errorField = StateField.define<{ at: number | null; deco: DecorationSet }>({
  create: () => ({ at: null, deco: Decoration.none }),
  update(value, tr) {
    let at = value.at === null ? null : tr.changes.mapPos(value.at);
    for (const e of tr.effects) {
      if (!e.is(setErrorLine)) continue;
      at = e.value !== null && e.value <= tr.state.doc.lines ? tr.state.doc.line(e.value).from : null;
    }
    if (at === null) return { at, deco: Decoration.none };
    const line = tr.state.doc.lineAt(at);
    return { at: line.from, deco: Decoration.set([errorDecoration.range(line.from)]) };
  },
  provide: (f) => [
    EditorView.decorations.from(f, (v) => v.deco),
    gutterLineClass.from(f, (v) => (v.at === null ? RangeSet.empty : RangeSet.of([errorGutter.range(v.at)]))),
  ],
});

type TomlEditorProps = {
  value: string;
  onChange: (text: string) => void;
  /** Ctrl+S (Cmd+S). */
  onSave: () => void;
  /** The line the loader's message names (1-based), marked; null: none. */
  errorLine: number | null;
  disabled?: boolean;
  label: string;
};

/** A TOML text editor with line numbers, highlighting and one marked error line. */
export default function TomlEditor({ value, onChange, onSave, errorLine, disabled = false, label }: TomlEditorProps) {
  const host = useRef<HTMLDivElement>(null);
  const view = useRef<EditorView | null>(null);
  const editable = useRef(new Compartment());
  const latest = useRef({ onChange, onSave });
  latest.current = { onChange, onSave };
  const applying = useRef(false);

  useEffect(() => {
    if (!host.current) return;
    const v = new EditorView({
      parent: host.current,
      state: EditorState.create({
        doc: value,
        extensions: [
          lineNumbers(),
          highlightActiveLineGutter(),
          highlightActiveLine(),
          drawSelection(),
          history(),
          bracketMatching(),
          tomlLanguage,
          syntaxHighlighting(highlight),
          theme,
          errorField,
          editable.current.of([EditorView.editable.of(!disabled), EditorState.readOnly.of(disabled)]),
          EditorView.contentAttributes.of({ "aria-label": label, spellcheck: "false" }),
          keymap.of([
            {
              key: "Mod-s",
              preventDefault: true,
              run: () => {
                latest.current.onSave();
                return true;
              },
            },
            ...historyKeymap,
            ...defaultKeymap,
          ]),
          EditorView.updateListener.of((u) => {
            if (u.docChanged && !applying.current) latest.current.onChange(u.state.doc.toString());
          }),
        ],
      }),
    });
    view.current = v;
    return () => {
      v.destroy();
      view.current = null;
    };
    // Made once; the effects below keep it in step with the props.
  }, []);

  // A text given from outside (read, reloaded, saved elsewhere) replaces the document.
  useEffect(() => {
    const v = view.current;
    if (!v || v.state.doc.toString() === value) return;
    applying.current = true;
    try {
      v.dispatch({ changes: { from: 0, to: v.state.doc.length, insert: value } });
    } finally {
      applying.current = false;
    }
  }, [value]);

  useEffect(() => {
    view.current?.dispatch({
      effects: editable.current.reconfigure([EditorView.editable.of(!disabled), EditorState.readOnly.of(disabled)]),
    });
  }, [disabled]);

  useEffect(() => {
    const v = view.current;
    if (!v) return;
    const line = errorLine !== null && errorLine <= v.state.doc.lines ? errorLine : null;
    v.dispatch({
      effects: [
        setErrorLine.of(line),
        ...(line !== null ? [EditorView.scrollIntoView(v.state.doc.line(line).from, { y: "center" })] : []),
      ],
    });
  }, [errorLine]);

  return (
    <div
      ref={host}
      data-editor="toml"
      className="min-h-0 overflow-hidden rounded-md border border-line focus-within:border-accent [&_.cm-editor]:h-full"
    />
  );
}
