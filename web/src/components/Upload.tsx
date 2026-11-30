import { useRef, useState } from "react";
import { api } from "../api";

interface Props {
  enabled: boolean;
  onUploaded: (id: number) => void;
}

export function Upload({ enabled, onUploaded }: Props) {
  const input = useRef<HTMLInputElement>(null);
  const [dragging, setDragging] = useState(false);
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState<string | null>(null);

  async function send(files: FileList | null) {
    if (!files?.length) return;
    setBusy(true);
    setMessage(null);
    try {
      let last: number | null = null;
      for (const file of Array.from(files)) {
        const r = await api.upload(file);
        last = r.id;
        if (r.duplicate) setMessage(`${file.name} was already processed; showing the stored result.`);
      }
      if (last != null) onUploaded(last);
    } catch (e) {
      setMessage(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
      if (input.current) input.current.value = "";
    }
  }

  if (!enabled) {
    return (
      <div className="upload disabled">
        <b>Replay mode.</b> No model calls are made: pick a processed document to replay how the
        pipeline handled it. Set <code>ANTHROPIC_API_KEY</code> and restart{" "}
        <code>docclass serve</code> to process new uploads.
      </div>
    );
  }
  return (
    <div
      className={dragging ? "upload dragging" : "upload"}
      onDragOver={(e) => {
        e.preventDefault();
        setDragging(true);
      }}
      onDragLeave={() => setDragging(false)}
      onDrop={(e) => {
        e.preventDefault();
        setDragging(false);
        void send(e.dataTransfer.files);
      }}
    >
      <input
        ref={input}
        type="file"
        accept="image/png,image/jpeg,image/tiff"
        multiple
        hidden
        onChange={(e) => void send(e.target.files)}
      />
      <button className="primary" onClick={() => input.current?.click()} disabled={busy}>
        {busy ? "Uploading…" : "Upload scans"}
      </button>
      <span className="muted">or drop PNG, JPEG or TIFF files here</span>
      {message && <div className="upload-message">{message}</div>}
    </div>
  );
}
