export interface ContrastOption {
  value: string;
  label: string;
  mode: string;
}

export function MissingFile({ what }: { what: string }) {
  return <p className="text-muted-foreground text-sm">{what} is not available in this bundle.</p>;
}
