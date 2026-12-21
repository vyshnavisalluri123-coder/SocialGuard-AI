// Live character counter for text tools
document.addEventListener("DOMContentLoaded", function () {
  var box = document.getElementById("text");
  var count = document.getElementById("count");
  if (box && count) {
    var update = function () { count.textContent = box.value.length; };
    box.addEventListener("input", update);
    update();
  }
  // Disable the submit button after click to avoid double submissions
  var form = document.getElementById("toolForm");
  if (form) {
    form.addEventListener("submit", function () {
      var btn = form.querySelector("button");
      if (btn) { btn.disabled = true; btn.textContent = "Analyzing..."; }
    });
  }
});
