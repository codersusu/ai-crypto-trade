"use strict";
const gate = document.getElementById("gate");
gate.addEventListener("submit", async event => {
  event.preventDefault();
  const btn = gate.querySelector("button");
  const pw = document.getElementById("pw");
  const msg = document.getElementById("msg");
  btn.disabled = true;
  msg.textContent = "";
  try {
    const response = await fetch("/login", {method:"POST", headers:{"Content-Type":"application/json"},
      body: JSON.stringify({password:pw.value})});
    if (response.ok) location.replace("/");
    else {
      msg.textContent = response.status === 401 ? "密码不正确，请重试" : response.status === 429 ?
        "尝试次数过多，请在五分钟后重试" : "登录未成功，请检查域名或服务状态";
      pw.select();
    }
  } catch {
    msg.textContent = "连接失败，请稍后重试";
  } finally { btn.disabled = false; }
});
