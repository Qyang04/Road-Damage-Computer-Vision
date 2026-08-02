export function singularize(label) {
  if (/ies$/i.test(label)) return label.replace(/ies$/i, "y");
  if (/(ches|shes|xes|zes|sses)$/i.test(label)) return label.replace(/es$/i, "");
  if (/s$/i.test(label) && !/ss$/i.test(label)) return label.replace(/s$/i, "");
  return label;
}
