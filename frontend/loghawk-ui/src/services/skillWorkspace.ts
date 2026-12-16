import type { SelectedSkill, SkillCategory, SkillDetail, SkillSelection } from "../types/api";

export const skillCategories: { id: SkillCategory; label: string; plural: string; purpose: string }[] = [
  { id: "investigation", label: "Investigation", plural: "Investigation Skills", purpose: "Guide evidence gathering, tool use and assessment." },
  { id: "raw_log_correlation", label: "Raw-Log Correlation", plural: "Raw-Log Correlation Skills", purpose: "Guide analysis of the raw-log records supplied to the correlation model." },
  { id: "remediation", label: "Remediation", plural: "Remediation Skills", purpose: "Guide plans using registered remediation, verification and rollback tasks." },
];
export const skillCategory = (id: string) => skillCategories.find(item => item.id === id) ?? skillCategories[0]!;
export const skillUrl = (category: SkillCategory, id?: string) => "/skills/" + category + (id ? "/" + encodeURIComponent(id) : "");
export const utf8Bytes = (text: string) => new TextEncoder().encode(text).length;
export const skillDate = (value: string | null) => value ? new Date(value).toLocaleString() : "Packaged with LogHawk";
export const packageText = (resources: Record<string, string>) => JSON.stringify(Object.keys(resources).sort().map(path => [path, resources[path]]));
export const validReference = (path: string) => /^references\/[^/\\:<>"|?*\u0000-\u001f\u007f]+\.md$/.test(path)
  && path.length <= 240 && path.split("/").every(part => part === part.trim() && !part.endsWith("."));
export function changedFiles(before: Record<string, string>, after: Record<string, string>) {
  return [...new Set([...Object.keys(before), ...Object.keys(after)])].sort().map(path => ({ path,
    kind: !(path in before) ? "added" : !(path in after) ? "removed" : before[path] === after[path] ? "unchanged" : "modified",
  }));
}
export interface DiffLine { kind: "same" | "add" | "remove"; text: string; before: number | null; after: number | null }
export function lineDiff(before: string, after: string): { lines: DiffLine[]; coarse: boolean } {
  const a = before.match(/[^\n]*\n|[^\n]+$/g) ?? [], b = after.match(/[^\n]*\n|[^\n]+$/g) ?? [];
  let prefix = 0, suffix = 0;
  while (prefix < a.length && prefix < b.length && a[prefix] === b[prefix]) prefix++;
  while (suffix < a.length - prefix && suffix < b.length - prefix && a[a.length - 1 - suffix] === b[b.length - 1 - suffix]) suffix++;
  const x = a.slice(prefix, a.length - suffix), y = b.slice(prefix, b.length - suffix);
  const coarse = (x.length + 1) * (y.length + 1) > 300000;
  const changes: { kind: DiffLine["kind"]; text: string }[] = a.slice(0, prefix).map(text => ({ kind: "same", text }));
  if (coarse) {
    changes.push(...x.map(text => ({ kind: "remove" as const, text })), ...y.map(text => ({ kind: "add" as const, text })));
  } else {
    const width = y.length + 1, table = new Uint32Array((x.length + 1) * width);
    for (let i = x.length - 1; i >= 0; i--) for (let j = y.length - 1; j >= 0; j--)
      table[i * width + j] = x[i] === y[j] ? table[(i + 1) * width + j + 1]! + 1 : Math.max(table[(i + 1) * width + j]!, table[i * width + j + 1]!);
    let i = 0, j = 0;
    while (i < x.length || j < y.length) {
      if (i < x.length && j < y.length && x[i] === y[j]) { changes.push({ kind: "same", text: x[i++]! }); j++; }
      else if (i < x.length && (j === y.length || table[(i + 1) * width + j]! >= table[i * width + j + 1]!)) changes.push({ kind: "remove", text: x[i++]! });
      else changes.push({ kind: "add", text: y[j++]! });
    }
  }
  changes.push(...a.slice(a.length - suffix).map(text => ({ kind: "same" as const, text })));
  let left = 0, right = 0;
  return { coarse, lines: changes.map(row => ({ ...row, before: row.kind === "add" ? null : ++left, after: row.kind === "remove" ? null : ++right })) };
}

// Only IDs are submitted. The remaining fields are display metadata from saved settings.
export const selectionPairs = (skills: readonly SelectedSkill[]): SkillSelection[] =>
  skills.map(({ skill_id, revision_id }) => ({ skill_id, revision_id }));
export const selectionKey = (skills: readonly SelectedSkill[] | null) =>
  skills === null ? "legacy" : JSON.stringify(selectionPairs(skills));
export const savedSkillNames = (value: unknown): string[] => Array.isArray(value)
  ? value.filter((name): name is string => typeof name === "string") : [];
export function restoreSkillSelection(pairs: unknown, metadata: unknown, category: SkillCategory): SelectedSkill[] | null {
  if (!Array.isArray(pairs)) return null;
  const entries = Array.isArray(metadata) ? metadata : [];
  const selected: SelectedSkill[] = [], seen = new Set<string>();
  for (const value of pairs) {
    if (!value || typeof value !== "object") return null;
    const pair = value as Record<string, unknown>;
    const id = pair.skill_id, revision = pair.revision_id;
    if (typeof id !== "string" || typeof revision !== "string" || id.length > 128
      || !(/^[0-9a-f]{32}$/.test(id) || new RegExp("^builtin:" + category + ":[a-z0-9]+(?:-[a-z0-9]+)*$").test(id))
      || !/^(?:builtin-[0-9a-f]{64}|[0-9a-f]{32})$/.test(revision) || seen.has(id)) return null;
    seen.add(id);
    const meta = entries.find(item => item && typeof item === "object"
      && item.skill_id === id && item.revision_id === revision) as Record<string, unknown> | undefined;
    selected.push({ skill_id: id, revision_id: revision,
      name: typeof meta?.name === "string" ? meta.name : id,
      userid: typeof meta?.userid === "string" ? meta.userid : "Saved owner unavailable",
      builtin: id.startsWith("builtin:"),
      revision_number: typeof meta?.revision_number === "number" && Number.isInteger(meta.revision_number) && meta.revision_number > 0 ? meta.revision_number : 0,
      version: typeof meta?.version === "string" ? meta.version : "" });
  }
  return selected;
}
export function selectedSkillFromDetail(value: SkillDetail): SelectedSkill {
  if (value.deleted_at || value.revision.status !== "READY") throw new Error("This skill revision is not available for selection.");
  return { skill_id: value.id, revision_id: value.revision.id, name: value.name,
    userid: value.userid, builtin: value.builtin, revision_number: value.revision.number, version: value.version || "" };
}
export const skillRevisionLink = (category: SkillCategory, skill: SkillSelection) => ({
  path: skillUrl(category, skill.skill_id), query: { revision: skill.revision_id },
});
