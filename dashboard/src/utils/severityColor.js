export const severityColor = (score) => {
  if (score < 0.33) return '#2ecc71';  // LOW
  if (score < 0.66) return '#f39c12';  // MEDIUM
  return '#e74c3c';                    // HIGH
};