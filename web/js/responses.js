// One selected answer per turn. Other attempts stay available without entering the model's history.
export const MAX_REGENERATIONS = 3;

export function attempts(message) {
  const { alternatives = [], responseIndex = 0, ...current } = message;
  const versions = alternatives.slice(0, MAX_REGENERATIONS);
  versions.splice(responseIndex, 0, current);
  return versions;
}

export function chooseResponse(versions, index) {
  const { alternatives, responseIndex, ...current } = versions[index];
  return { ...current, alternatives: versions.filter((_, at) => at !== index), responseIndex: index };
}
