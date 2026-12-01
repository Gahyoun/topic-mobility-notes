// Static research notes use PBKDF2-SHA256 and AES-256-GCM envelopes.
(() => {
  "use strict";

  const keyPrefix = "topic-notes-key";
  const encoder = new TextEncoder();
  const bytes = (base64) => Uint8Array.from(atob(base64), (char) => char.charCodeAt(0));
  const cacheKey = (blob) => `${keyPrefix}:${blob.iter}:${blob.salt}`;

  async function load(url) {
    const response = await fetch(url, {cache: "no-store"});
    if (!response.ok) throw new Error("Research note unavailable");
    return response.json();
  }

  async function derive(password, blob) {
    const base = await crypto.subtle.importKey("raw", encoder.encode(password), "PBKDF2", false, ["deriveKey"]);
    return crypto.subtle.deriveKey(
      {name: "PBKDF2", hash: "SHA-256", salt: bytes(blob.salt), iterations: blob.iter},
      base, {name: "AES-GCM", length: 256}, true, ["decrypt"]);
  }

  async function open(key, blob) {
    const plaintext = await crypto.subtle.decrypt(
      {name: "AES-GCM", iv: bytes(blob.iv), additionalData: encoder.encode(blob.aad)}, key, bytes(blob.ct));
    if (blob.enc === "gzip") {
      return new Response(new Blob([plaintext]).stream().pipeThrough(new DecompressionStream("gzip"))).json();
    }
    return JSON.parse(new TextDecoder().decode(plaintext));
  }

  async function remember(key, blob) {
    try {
      const raw = new Uint8Array(await crypto.subtle.exportKey("raw", key));
      sessionStorage.setItem(cacheKey(blob), btoa(String.fromCharCode(...raw)));
      sessionStorage.removeItem(keyPrefix);
    } catch (_) {
      // The unlocked document remains usable when session storage is disabled.
    }
  }

  function lock() {
    try {
      for (const name of Object.keys(sessionStorage)) {
        if (name === keyPrefix || name.startsWith(keyPrefix + ":")) sessionStorage.removeItem(name);
      }
    } catch (_) {
      // Reloading also clears the document when session storage is disabled.
    }
    location.reload();
  }

  // A page restored from the back/forward cache must recheck its unlock state.
  window.addEventListener("pageshow", (event) => {
    if (event.persisted) location.reload();
  });

  async function unlock(url, show) {
    const form = document.getElementById("unlock");
    const input = document.getElementById("pw");
    const error = document.getElementById("err");
    const button = form.querySelector("button");
    const buttonLabel = button.textContent;
    const pending = load(url).catch(() => null);
    let manuallyUnlocking = false;

    form.addEventListener("submit", async (event) => {
      event.preventDefault();
      manuallyUnlocking = true;
      error.textContent = "";
      input.removeAttribute("aria-invalid");
      button.disabled = true;
      button.textContent = "여는 중…";

      try {
        const blob = await pending || await load(url);
        const key = await derive(input.value, blob);
        const content = await open(key, blob);
        await remember(key, blob);
        input.value = "";
        show(content, true);
      } catch (failure) {
        if (failure.name === "OperationError") {
          error.textContent = "비밀번호를 다시 확인하세요.";
          input.setAttribute("aria-invalid", "true");
          input.select();
        } else {
          error.textContent = "연구 노트를 불러오지 못했습니다. 잠시 후 다시 시도하세요.";
        }
        button.disabled = false;
        button.textContent = buttonLabel;
      }
    });

    const blob = await pending;
    if (manuallyUnlocking || !blob) return;
    let content;
    try {
      const current = sessionStorage.getItem(cacheKey(blob));
      const raw = current || sessionStorage.getItem(keyPrefix);
      if (!raw) return;
      const key = await crypto.subtle.importKey("raw", bytes(raw), "AES-GCM", true, ["decrypt"]);
      content = await open(key, blob);
      if (!manuallyUnlocking && !current) await remember(key, blob);
    } catch (_) {
      return;
    }
    if (!manuallyUnlocking) show(content, false);
  }

  window.topicNotes = {unlock, lock};
})();
