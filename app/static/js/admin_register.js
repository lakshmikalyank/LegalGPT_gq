(function () {
    var form = document.getElementById("adminRegisterForm");
    var box = document.getElementById("admFormError");
    var menu = document.getElementById("admMenu"), links = document.getElementById("admLinks");
    if (menu) menu.addEventListener("click", function () { links.classList.toggle("open"); });
  
    document.querySelectorAll(".adm-eye").forEach(function (b) {
      b.addEventListener("click", function () {
        var i = document.getElementById(b.dataset.target), show = i.type === "password";
        i.type = show ? "text" : "password";
        b.innerHTML = show ? '<i class="bi bi-eye-slash"></i>' : '<i class="bi bi-eye"></i>';
      });
    });
    if (!form) return;
  
    function bad(msg, field) {
      box.textContent = msg; box.hidden = false;
      form.querySelectorAll("input").forEach(function (i) { i.classList.remove("invalid"); });
      field.classList.add("invalid"); field.focus();
    }
    form.addEventListener("submit", function (e) {
      var f = form.elements;
      if (f.full_name.value.trim().length < 3) { e.preventDefault(); return bad("Enter your full name (at least 3 characters).", f.full_name); }
      if (!/^[^@\s]+@[^@\s]+\.[^@\s]+$/.test(f.email.value.trim())) { e.preventDefault(); return bad("Enter a valid email address.", f.email); }
      if (f.password.value.length < 6) { e.preventDefault(); return bad("Password must be at least 6 characters.", f.password); }
      if (f.password.value !== f.confirm_password.value) { e.preventDefault(); return bad("Passwords do not match.", f.confirm_password); }
      if (!f.admin_secret_key.value.trim()) { e.preventDefault(); return bad("Enter the admin secret key.", f.admin_secret_key); }
    });
  })();
  