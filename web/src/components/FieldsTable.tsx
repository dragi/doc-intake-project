type Value = unknown;

function isRecordList(v: Value): v is Record<string, Value>[] {
  return Array.isArray(v) && v.length > 0 && v.every((x) => x && typeof x === "object");
}

function Scalar({ value }: { value: Value }) {
  if (value === null || value === undefined || value === "") {
    return <span className="muted">not on page</span>;
  }
  if (Array.isArray(value)) {
    return value.length ? <>{value.map(String).join(", ")}</> : <span className="muted">none</span>;
  }
  return <>{String(value)}</>;
}

function label(key: string): string {
  return key.replace(/_/g, " ");
}

/** Extracted fields: scalars as rows, lists of objects (line items, positions) as sub-tables. */
export function FieldsTable({ fields }: { fields: Record<string, Value> }) {
  const entries = Object.entries(fields);
  return (
    <table className="fields">
      <tbody>
        {entries.map(([key, value]) =>
          isRecordList(value) ? (
            <tr key={key}>
              <th>{label(key)}</th>
              <td>
                <div className="table-scroll">
                  <table className="subtable">
                    <thead>
                      <tr>
                        {Object.keys(value[0]).map((k) => (
                          <th key={k}>{label(k)}</th>
                        ))}
                      </tr>
                    </thead>
                    <tbody>
                      {value.map((row, i) => (
                        <tr key={i}>
                          {Object.keys(value[0]).map((k) => (
                            <td key={k}>
                              <Scalar value={row[k]} />
                            </td>
                          ))}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </td>
            </tr>
          ) : (
            <tr key={key}>
              <th>{label(key)}</th>
              <td>
                <Scalar value={value} />
              </td>
            </tr>
          ),
        )}
      </tbody>
    </table>
  );
}
