// SocialGuard AI — Interactive UI helpers (vanilla JS, CSP-safe, zero external deps)
document.addEventListener("DOMContentLoaded", function () {
  // 1. Mobile sidebar drawer toggle
  var menuBtn = document.getElementById("mobileMenuBtn");
  var sidebar = document.getElementById("sidebar");
  var backdrop = document.getElementById("sidebarBackdrop");
  function closeSidebar() {
    if (sidebar) sidebar.classList.remove("open");
    if (backdrop) backdrop.classList.remove("open");
  }
  if (menuBtn && sidebar && backdrop) {
    menuBtn.addEventListener("click", function () {
      sidebar.classList.toggle("open");
      backdrop.classList.toggle("open");
    });
    backdrop.addEventListener("click", closeSidebar);
    document.addEventListener("keydown", function (e) {
      if (e.key === "Escape") closeSidebar();
    });
  }

  // 2. Dismiss flash notifications
  document.querySelectorAll("[data-dismiss-flash]").forEach(function (btn) {
    btn.addEventListener("click", function () {
      var el = btn.closest(".flash");
      if (el) el.remove();
    });
  });

  // 3. Password show / hide toggles
  document.querySelectorAll("[data-toggle-password]").forEach(function (btn) {
    btn.addEventListener("click", function () {
      var targetId = btn.getAttribute("data-toggle-password");
      var input = document.getElementById(targetId);
      if (!input) return;
      var showing = input.type === "text";
      input.type = showing ? "password" : "text";
      btn.setAttribute("aria-label", showing ? "Show password" : "Hide password");
      btn.setAttribute("title", showing ? "Show password" : "Hide password");
      var eyeOpen = btn.querySelector(".eye-open");
      var eyeOff = btn.querySelector(".eye-off");
      if (eyeOpen && eyeOff) {
        eyeOpen.style.display = showing ? "" : "none";
        eyeOff.style.display = showing ? "none" : "";
      }
    });
  });

  // 4. Live password strength meter on registration
  var regPw = document.getElementById("regPassword");
  var pwFill = document.getElementById("pwStrengthFill");
  var pwText = document.getElementById("pwStrengthText");
  if (regPw && pwFill && pwText) {
    var evalPw = function () {
      var v = regPw.value || "";
      var score = 0;
      if (v.length >= 8) score++;
      if (v.length >= 12) score++;
      if (/[A-Z]/.test(v) && /[a-z]/.test(v)) score++;
      if (/\d/.test(v)) score++;
      if (/[^A-Za-z0-9]/.test(v)) score++;
      var pct = Math.min(100, score * 20);
      pwFill.style.width = v.length ? pct + "%" : "0%";
      if (!v.length) {
        pwText.textContent = "Use at least 8 characters with letters and numbers.";
      } else if (score <= 2) {
        pwFill.style.backgroundColor = "#ef4444";
        pwText.textContent = "Weak — add length, uppercase letters, numbers, or symbols.";
      } else if (score <= 3) {
        pwFill.style.backgroundColor = "#f59e0b";
        pwText.textContent = "Moderate — add a symbol or extra characters for stronger security.";
      } else {
        pwFill.style.backgroundColor = "#10b981";
        pwText.textContent = "Strong password.";
      }
    };
    regPw.addEventListener("input", evalPw);
    evalPw();
  }

  // 5. Live character counter for text detection tools
  var box = document.getElementById("text");
  var count = document.getElementById("count");
  if (box && count) {
    var updateCount = function () {
      count.textContent = box.value.length;
    };
    box.addEventListener("input", updateCount);
    updateCount();
  }

  // 6. Quick sample preset buttons (text tools)
  document.querySelectorAll("[data-sample-text]").forEach(function (chip) {
    chip.addEventListener("click", function () {
      var target = document.getElementById("text");
      if (!target) return;
      target.value = chip.getAttribute("data-sample-text") || "";
      target.dispatchEvent(new Event("input"));
      target.focus();
    });
  });

  // 7. Quick sample preset buttons (fake account form)
  document.querySelectorAll("[data-sample-account]").forEach(function (chip) {
    chip.addEventListener("click", function () {
      try {
        var data = JSON.parse(chip.getAttribute("data-sample-account"));
        ["username", "followers", "following", "posts", "age_days"].forEach(function (k) {
          var el = document.getElementById("fa_" + k);
          if (el && data[k] !== undefined) el.value = data[k];
        });
        var pic = document.getElementById("pic");
        var bio = document.getElementById("bio");
        if (pic) pic.checked = Boolean(data.has_pic);
        if (bio) bio.checked = Boolean(data.has_bio);
      } catch (err) {
        // Ignore malformed preset
      }
    });
  });

  // 8. Prevent double submissions on analysis forms & restore on bfcache back-navigation
  document.querySelectorAll("form[data-analyze-form]").forEach(function (form) {
    form.addEventListener("submit", function () {
      var btn = form.querySelector("button[type='submit'], button.btn-primary");
      if (btn && !btn.disabled) {
        btn.disabled = true;
        btn.setAttribute("data-orig-text", btn.textContent.trim());
        btn.textContent = "Analyzing...";
      }
    });
  });
  window.addEventListener("pageshow", function () {
    document.querySelectorAll("form[data-analyze-form] button[data-orig-text]").forEach(function (btn) {
      btn.disabled = false;
      btn.textContent = btn.getAttribute("data-orig-text");
    });
  });

  // 9. Confirmation prompts on destructive forms (CSP-safe, no inline onclick)
  document.querySelectorAll("form[data-confirm]").forEach(function (form) {
    form.addEventListener("submit", function (e) {
      var msg = form.getAttribute("data-confirm") || "Are you sure?";
      if (!window.confirm(msg)) {
        e.preventDefault();
      }
    });
  });

  // 10. Safe image moderation dropzone
  var dropzone = document.getElementById("imageDropzone");
  var fileInput = document.getElementById("imageInput");
  var fileLabel = document.getElementById("selectedFileName");
  function updateFileInfo(files) {
    if (!fileLabel) return;
    if (!files || !files.length) {
      fileLabel.textContent = "";
      return;
    }
    var f = files[0];
    var kb = (f.size / 1024).toFixed(1);
    if (f.size > 5 * 1024 * 1024) {
      fileLabel.style.color = "#ef4444";
      fileLabel.textContent = f.name + " (" + kb + " KB) — exceeds 5 MB limit!";
    } else {
      fileLabel.style.color = "#14b8a6";
      fileLabel.textContent = "Selected: " + f.name + " (" + kb + " KB)";
    }
  }
  if (fileInput) {
    fileInput.addEventListener("change", function () {
      updateFileInfo(fileInput.files);
    });
  }
  if (dropzone && fileInput) {
    ["dragenter", "dragover"].forEach(function (ev) {
      dropzone.addEventListener(ev, function (e) {
        e.preventDefault();
        dropzone.classList.add("dragover");
      });
    });
    ["dragleave", "drop"].forEach(function (ev) {
      dropzone.addEventListener(ev, function (e) {
        e.preventDefault();
        dropzone.classList.remove("dragover");
      });
    });
    dropzone.addEventListener("drop", function (e) {
      if (e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files.length) {
        fileInput.files = e.dataTransfer.files;
        updateFileInfo(fileInput.files);
      }
    });
  }

  // 11. SVG chart segment sizing (data-driven without inline styles blocked by CSP)
  document.querySelectorAll("[data-width-pct]").forEach(function (el) {
    var pct = parseFloat(el.getAttribute("data-width-pct"));
    if (!isNaN(pct)) {
      el.style.width = Math.max(0, Math.min(100, pct)) + "%";
    }
  });

  // 12. Batch comment moderation demo loader & live line counter
  var batchBox = document.getElementById("batchComments");
  var batchCount = document.getElementById("batchLineCount");
  var loadSampleBtn = document.getElementById("loadSampleBatchBtn");
  var clearBatchBtn = document.getElementById("clearBatchBtn");
  function updateBatchCount() {
    if (!batchBox || !batchCount) return;
    var lines = (batchBox.value || "").split(/\r?\n/).filter(function (l) {
      return l.trim().length >= 3;
    });
    batchCount.textContent = lines.length;
  }
  if (batchBox) {
    batchBox.addEventListener("input", updateBatchCount);
    updateBatchCount();
  }
  if (loadSampleBtn && batchBox) {
    loadSampleBtn.addEventListener("click", function () {
      batchBox.value = loadSampleBtn.getAttribute("data-sample-batch") || "";
      updateBatchCount();
      batchBox.focus();
    });
  }
  if (clearBatchBtn && batchBox) {
    clearBatchBtn.addEventListener("click", function () {
      batchBox.value = "";
      updateBatchCount();
      batchBox.focus();
    });
  }
});
