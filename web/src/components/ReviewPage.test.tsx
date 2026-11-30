import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import type { DocDetail, Info } from "../api";
import { ReviewForm } from "./ReviewPage";

const info: Info = {
  mode: "replay",
  sample_data: false,
  threshold: 0.85,
  model: "claude-opus-5-5",
  agent_model: "claude-opus-5-5",
  types: ["invoice", "receipt", "memo", "letter"].map((value) => ({ value, description: "" })),
};

const doc: DocDetail = {
  id: 6, name: "scan.png", path: "data/docs/scan.png", status: "needs_review", doc_type: "memo",
  confidence: 0.6, review_reason: "Faded scan.", cost_usd: 0.04, updated_at: "", reasoning: null,
  fields: null, error: null, steps: [], reviews: [],
};

test("defaults to the best guess and posts the reviewer's choice", async () => {
  const fetchMock = vi.fn().mockResolvedValue(new Response(JSON.stringify({ id: 6 }), { status: 200 }));
  vi.stubGlobal("fetch", fetchMock);
  const onDone = vi.fn();
  render(<ReviewForm doc={doc} info={info} onDone={onDone} />);

  expect(screen.getByRole("button", { name: "Confirm memo" })).toBeInTheDocument();
  await userEvent.click(screen.getByLabelText(/letter/));
  await userEvent.type(screen.getByLabelText(/Note for the record/), "signed on letterhead");
  await userEvent.click(screen.getByRole("button", { name: "Save as letter" }));

  const [url, init] = fetchMock.mock.calls[0];
  expect(url).toBe("/api/documents/6/review");
  expect(JSON.parse(init.body)).toEqual({ label: "letter", note: "signed on letterhead" });
  expect(onDone).toHaveBeenCalled();
  vi.unstubAllGlobals();
});

test("shows the API's error and keeps the form open", async () => {
  vi.stubGlobal(
    "fetch",
    vi.fn().mockResolvedValue(new Response(JSON.stringify({ detail: "no document 6" }), { status: 404 })),
  );
  const onDone = vi.fn();
  render(<ReviewForm doc={doc} info={info} onDone={onDone} />);
  await userEvent.click(screen.getByRole("button", { name: "Confirm memo" }));
  expect(await screen.findByText("no document 6")).toBeInTheDocument();
  expect(onDone).not.toHaveBeenCalled();
  vi.unstubAllGlobals();
});
