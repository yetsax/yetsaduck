// Fetch the robot model and the walking network from the Open Duck repositories.
//
// The same list as in the Python package: every file is pinned to one commit and checked against a
// SHA-256 hash. Nothing of it is stored in this repository.

async function sha256(bytes) {
  const hash = new Uint8Array(await crypto.subtle.digest("SHA-256", bytes));
  return [...hash].map((byte) => byte.toString(16).padStart(2, "0")).join("");
}

/** Returns { robot: Map(name -> bytes), policy: Map(name -> bytes) }. */
export async function loadUpstream(manifest, onProgress = () => {}, get = fetch) {
  const jobs = Object.entries(manifest).flatMap(([section, { repo, commit, root, files }]) =>
    Object.entries(files).map(([name, hash]) => ({ section, repo, commit, root, name, hash })),
  );
  const loaded = Object.fromEntries(Object.keys(manifest).map((section) => [section, new Map()]));
  let done = 0;
  await Promise.all(
    jobs.map(async ({ section, repo, commit, root, name, hash }) => {
      const path = [root, name].filter(Boolean).join("/");
      const response = await get(`https://raw.githubusercontent.com/${repo}/${commit}/${path}`);
      if (!response.ok) throw new Error(`${name}: ${response.status}`);
      const bytes = new Uint8Array(await response.arrayBuffer());
      if ((await sha256(bytes)) !== hash) throw new Error(`${name} is not the expected file`);
      loaded[section].set(name, bytes);
      onProgress(++done / jobs.length);
    }),
  );
  return loaded;
}
