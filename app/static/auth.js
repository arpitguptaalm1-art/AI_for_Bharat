/* SchemeSense — Authentication UI (Login / Sign Up / Logout / Saved Checks) */
(() => {
  const API_BASE = window.location.protocol === "file:" ? "http://127.0.0.1:8000" : "";

  const openAuthBtn = document.getElementById("navAuthBtn");
  const userMenuWrap = document.getElementById("navUserWrap");
  const userMenuBtn = document.getElementById("navUserBtn");
  const userDropdown = document.getElementById("navUserDropdown");
  const userAvatar = document.getElementById("navUserAvatar");
  const userNameEl = document.getElementById("navUserName");
  const userEmailEl = document.getElementById("navUserEmail");
  const savedChecksBtn = document.getElementById("navSavedChecksBtn");
  const logoutBtn = document.getElementById("navLogoutBtn");

  const modal = document.getElementById("authModal");
  const closeBtn = document.getElementById("authCloseBtn");
  const tabLogin = document.getElementById("authTabLogin");
  const tabSignup = document.getElementById("authTabSignup");
  const loginForm = document.getElementById("authLoginForm");
  const signupForm = document.getElementById("authSignupForm");
  const errorBox = document.getElementById("authErrorMsg");
  const okBox = document.getElementById("authSuccessMsg");
  const subtitle = document.getElementById("authSubtitle");

  const savedModal = document.getElementById("savedChecksModal");
  const savedCloseBtn = document.getElementById("savedCloseBtn");
  const savedList = document.getElementById("savedChecksList");

  let currentUser = null;

  function esc(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function clearAlerts() {
    if (errorBox) { errorBox.textContent = ""; errorBox.classList.add("hidden"); }
    if (okBox) { okBox.textContent = ""; okBox.classList.add("hidden"); }
  }

  function showError(msg) {
    clearAlerts();
    if (errorBox) { errorBox.textContent = msg; errorBox.classList.remove("hidden"); }
  }

  function showSuccess(msg) {
    clearAlerts();
    if (okBox) { okBox.textContent = msg; okBox.classList.remove("hidden"); }
  }

  function setMode(mode) {
    clearAlerts();
    const isSignup = mode === "signup";
    if (tabLogin) tabLogin.classList.toggle("active", !isSignup);
    if (tabSignup) tabSignup.classList.toggle("active", isSignup);
    if (loginForm) loginForm.classList.toggle("hidden", isSignup);
    if (signupForm) signupForm.classList.toggle("hidden", !isSignup);
    if (subtitle) {
      subtitle.textContent = isSignup
        ? "Create an account to save your eligibility checks securely."
        : "Sign in to access saved scheme assessments and protected features.";
    }
    setTimeout(() => {
      const target = isSignup
        ? document.getElementById("signupName")
        : document.getElementById("loginEmail");
      if (target) target.focus();
    }, 30);
  }

  function openModal(mode = "login", notice = "") {
    if (!modal) return;
    modal.classList.remove("hidden");
    document.body.classList.add("modal-open");
    setMode(mode);
    if (notice) showError(notice);
  }

  function closeModal() {
    if (!modal) return;
    modal.classList.add("hidden");
    document.body.classList.remove("modal-open");
    clearAlerts();
  }

  function closeDropdown() {
    if (userDropdown) userDropdown.classList.add("hidden");
  }

  function renderAuthState(user) {
    currentUser = user || null;
    if (openAuthBtn) openAuthBtn.classList.toggle("hidden", Boolean(currentUser));
    if (userMenuWrap) userMenuWrap.classList.toggle("hidden", !currentUser);
    if (currentUser) {
      const firstName = String(currentUser.full_name || "User").trim().split(/\s+/)[0];
      const initials = String(currentUser.full_name || "U")
        .trim()
        .split(/\s+/)
        .slice(0, 2)
        .map((p) => p[0]?.toUpperCase() || "")
        .join("");
      if (userAvatar) userAvatar.textContent = initials || "U";
      if (userNameEl) userNameEl.textContent = firstName;
      if (userEmailEl) userEmailEl.textContent = currentUser.email || "";
    } else {
      closeDropdown();
    }
  }

  async function refreshUser() {
    try {
      const res = await fetch(`${API_BASE}/api/v1/auth/me`, { credentials: "same-origin" });
      if (!res.ok) {
        renderAuthState(null);
        return null;
      }
      const data = await res.json();
      renderAuthState(data.user || null);
      return data.user || null;
    } catch {
      renderAuthState(null);
      return null;
    }
  }

  async function openSavedChecks() {
    closeDropdown();
    if (!savedModal || !savedList) return;
    savedModal.classList.remove("hidden");
    document.body.classList.add("modal-open");
    savedList.innerHTML = `<p class="muted" style="margin:0;">Loading your saved assessments...</p>`;
    try {
      const res = await fetch(`${API_BASE}/api/v1/eligibility/history`, { credentials: "same-origin" });
      if (res.status === 401) {
        savedModal.classList.add("hidden");
        openModal("login", "Please sign in to view your saved eligibility checks.");
        return;
      }
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      const items = data.items || [];
      if (!items.length) {
        savedList.innerHTML = `<p class="muted" style="margin:0;">No saved checks yet. Tick "Save this assessment" in the Eligibility Checker after logging in.</p>`;
        return;
      }
      savedList.innerHTML = items
        .map((item) => {
          const c = item.summary || {};
          const dt = item.created_at ? new Date(item.created_at).toLocaleString() : "";
          const name = item.profile?.full_name || "Assessment";
          const state = item.profile?.state || "All India";
          return `
            <div class="auth-saved-item">
              <div class="auth-saved-head">
                <strong>${esc(name)}</strong>
                <span class="muted" style="font-size:0.75rem;">${esc(dt)}</span>
              </div>
              <div class="muted" style="font-size:0.8rem;margin:2px 0 6px;">${esc(state)}</div>
              <div class="pill-row">
                <span class="mini-pill central">Checked: ${esc(c.total_checked ?? 0)}</span>
                <span class="badge-chip ok">Eligible: ${esc(c.eligible ?? 0)}</span>
                <span class="badge-chip warn">Potential: ${esc(c.potentially_eligible ?? 0)}</span>
              </div>
            </div>`;
        })
        .join("");
    } catch (err) {
      savedList.innerHTML = `<p style="color:#b91c1c;margin:0;">Could not load saved checks: ${esc(err.message)}</p>`;
    }
  }

  function closeSavedChecks() {
    if (savedModal) savedModal.classList.add("hidden");
    document.body.classList.remove("modal-open");
  }

  // Event bindings
  if (openAuthBtn) openAuthBtn.addEventListener("click", () => openModal("login"));
  if (closeBtn) closeBtn.addEventListener("click", closeModal);
  if (tabLogin) tabLogin.addEventListener("click", () => setMode("login"));
  if (tabSignup) tabSignup.addEventListener("click", () => setMode("signup"));

  if (modal) {
    modal.addEventListener("click", (e) => {
      if (e.target === modal) closeModal();
    });
  }
  if (savedModal) {
    savedModal.addEventListener("click", (e) => {
      if (e.target === savedModal) closeSavedChecks();
    });
  }
  if (savedCloseBtn) savedCloseBtn.addEventListener("click", closeSavedChecks);
  if (savedChecksBtn) savedChecksBtn.addEventListener("click", openSavedChecks);

  if (userMenuBtn) {
    userMenuBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      if (userDropdown) userDropdown.classList.toggle("hidden");
    });
  }
  document.addEventListener("click", (e) => {
    if (userMenuWrap && !userMenuWrap.contains(e.target)) closeDropdown();
  });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      if (modal && !modal.classList.contains("hidden")) closeModal();
      if (savedModal && !savedModal.classList.contains("hidden")) closeSavedChecks();
      closeDropdown();
    }
  });

  // Password visibility toggles
  document.querySelectorAll("[data-toggle-pw]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const input = document.getElementById(btn.getAttribute("data-toggle-pw"));
      if (!input) return;
      const show = input.type === "password";
      input.type = show ? "text" : "password";
      btn.textContent = show ? "Hide" : "Show";
    });
  });

  // Login submit
  if (loginForm) {
    loginForm.addEventListener("submit", async (e) => {
      e.preventDefault();
      clearAlerts();
      const btn = document.getElementById("loginSubmitBtn");
      const email = document.getElementById("loginEmail").value.trim();
      const password = document.getElementById("loginPassword").value;
      btn.disabled = true;
      btn.textContent = "Signing in...";
      try {
        const res = await fetch(`${API_BASE}/api/v1/auth/login`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          credentials: "same-origin",
          body: JSON.stringify({ email, password }),
        });
        const data = await res.json().catch(() => ({}));
        if (!res.ok) {
          showError(data.detail || `Login failed (HTTP ${res.status})`);
          return;
        }
        renderAuthState(data.user);
        loginForm.reset();
        showSuccess(`Welcome back, ${data.user.full_name}!`);
        setTimeout(closeModal, 600);
      } catch (err) {
        showError("Network error: " + err.message);
      } finally {
        btn.disabled = false;
        btn.textContent = "Sign In";
      }
    });
  }

  // Signup submit
  if (signupForm) {
    signupForm.addEventListener("submit", async (e) => {
      e.preventDefault();
      clearAlerts();
      const btn = document.getElementById("signupSubmitBtn");
      const full_name = document.getElementById("signupName").value.trim();
      const email = document.getElementById("signupEmail").value.trim();
      const password = document.getElementById("signupPassword").value;
      if (password.length < 6) {
        showError("Password must be at least 6 characters.");
        return;
      }
      btn.disabled = true;
      btn.textContent = "Creating account...";
      try {
        const res = await fetch(`${API_BASE}/api/v1/auth/register`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          credentials: "same-origin",
          body: JSON.stringify({ full_name, email, password }),
        });
        const data = await res.json().catch(() => ({}));
        if (!res.ok) {
          showError(data.detail || `Sign up failed (HTTP ${res.status})`);
          return;
        }
        renderAuthState(data.user);
        signupForm.reset();
        showSuccess("Account created! You are now signed in.");
        setTimeout(closeModal, 600);
      } catch (err) {
        showError("Network error: " + err.message);
      } finally {
        btn.disabled = false;
        btn.textContent = "Create Account";
      }
    });
  }

  // Logout
  if (logoutBtn) {
    logoutBtn.addEventListener("click", async () => {
      try {
        await fetch(`${API_BASE}/api/v1/auth/logout`, {
          method: "POST",
          credentials: "same-origin",
        });
      } finally {
        renderAuthState(null);
      }
    });
  }

  window.SchemeSenseAuth = {
    getUser: () => currentUser,
    isAuthenticated: () => Boolean(currentUser),
    openModal,
    refreshUser,
  };

  refreshUser();
})();
