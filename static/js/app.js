const KEY = 'lumina_master_key';
const $ = (selector) => document.querySelector(selector);
const state = {
  providers: [],
  editing: null,
  models: [],
  availableModels: [],
  modelsFetched: false,
};

const inlineProviderLogos = {
  gitee: String.raw`<svg fill="currentColor" fill-rule="evenodd" height="1em" style="flex:none;line-height:1" viewBox="0 0 24 24" width="1em" xmlns="http://www.w3.org/2000/svg"><title>GiteeAI</title><path clip-rule="evenodd" d="M15.08 14.637c.218.815.46 1.648.72 2.513.238.79-.472 1.1-.755.356a66.148 66.148 0 01-.864-2.402c-1.542.775-3.08 1.421-4.823 2.148.697 2.563 1.34 4.707 2.34 6.744.1.003.2.004.302.004 6.628 0 12-5.373 12-12 0-2.38-.693-4.598-1.888-6.464-3.117.281-5.881.738-8.42 1.308a39.775 39.775 0 001.077 6.587 97.459 97.459 0 003.64-1.718c.92-.46 1.808-.49.312.683a37.134 37.134 0 01-3.642 2.24zm6.614-9.712A11.993 11.993 0 0013.557.1c-.101 1.617-.07 3.658.052 5.603 2.44-.37 5.094-.627 8.085-.778zM11.962 0a37.821 37.821 0 00.152 5.948c-1.69.298-3.28.656-4.818 1.074-.067-.767-.1-1.467-.1-2.077a.8.8 0 00-1.6 0c0 .742.061 1.594.172 2.518-.767.234-1.524.484-2.276.75a.8.8 0 00.533 1.508c.65-.23 1.306-.458 1.969-.681.32 1.96.807 4.126 1.368 6.21.098.363.202.726.31 1.086-2.067.712-4.176 1.29-6.105 1.597A11.945 11.945 0 010 12C0 5.385 5.352.02 11.962 0zM2.515 19.352a11.985 11.985 0 008.237 4.584c-.797-1.463-1.792-3.706-2.628-6.182-1.86.712-3.769 1.208-5.61 1.598zm11.27-5.484a39.054 39.054 0 01-1.232-5.302 15.441 15.441 0 01-.277-1.388A74.043 74.043 0 007.46 8.556c.248 1.93.666 4.124 1.246 6.277l.264.983v.002l.013.046a56.801 56.801 0 002.134-.849 174.05 174.05 0 002.666-1.147z"></path></svg>`,
  volcengine: String.raw`<svg height="1em" style="flex:none;line-height:1" viewBox="0 0 24 24" width="1em" xmlns="http://www.w3.org/2000/svg"><title>Volcengine</title><path d="M19.44 10.153l-2.936 11.586a.215.215 0 00.214.261h5.87a.215.215 0 00.214-.261l-2.95-11.586a.214.214 0 00-.412 0zM3.28 12.778l-2.275 8.96A.214.214 0 001.22 22h4.532a.212.212 0 00.214-.165.214.214 0 000-.097l-2.276-8.96a.214.214 0 00-.41 0z" fill="#00E5E5"></path><path d="M7.29 5.359L3.148 21.738a.215.215 0 00.203.261h8.29a.214.214 0 00.215-.261L7.7 5.358a.214.214 0 00-.41 0z" fill="#006EFF"></path><path d="M14.44.15a.214.214 0 00-.41 0L8.366 21.739a.214.214 0 00.214.261H19.9a.216.216 0 00.171-.078.214.214 0 00.044-.183L14.439.15z" fill="#006EFF"></path><path d="M10.278 7.741L6.685 21.736a.214.214 0 00.214.264h7.17a.215.215 0 00.214-.264L10.688 7.741a.214.214 0 00-.41 0z" fill="#00E5E5"></path></svg>`,
  qianfan: String.raw`<svg height="1em" style="flex:none;line-height:1" viewBox="0 0 24 24" width="1em" xmlns="http://www.w3.org/2000/svg"><title>BaiduCloud</title><path d="M21.715 5.61l-3.983 2.31a.903.903 0 01-.896 0L12.44 5.384a.903.903 0 00-.897 0L7.156 7.92a.903.903 0 01-.896 0L2.276 5.617 12.002 0l9.713 5.61z" fill="#5BCA87"></path><path d="M18.641 9.467a.89.89 0 00-.438.77v5.072a.896.896 0 01-.445.77l-4.428 2.51a.884.884 0 00-.445.777v4.607l4.429-2.536 5.31-3.047V7.157l-3.983 2.31z" fill="#EC5D3E"></path><path d="M10.98 18.941a.936.936 0 00-.305-.352l-4.429-2.516a.903.903 0 01-.431-.764v-5.078a.89.89 0 00-.452-.757l-.451-.26L1.38 7.158V18.39l5.311 3.047L11.126 24v-4.608a.881.881 0 00-.146-.45z" fill="#2464F5"></path></svg>`,
  aliyun: String.raw`<svg height="1em" style="flex:none;line-height:1" viewBox="0 0 24 24" width="1em" xmlns="http://www.w3.org/2000/svg"><title>BaiLian</title><path d="M6.336 8.919v6.162l5.335-3.083L6.337 8.92z" fill="#1C54E3"></path><path d="M21.394 5.288s-.006-.006-.01-.006L17.01 2.754 6.336 8.92l5.335 3.082 9.701-5.6.016-.01a.635.635 0 00.006-1.1v-.003z" fill="#AA9AFF"></path><path d="M21.71 12.465a.62.62 0 00-.316.085s-.006 0-.009.003l-4.375 2.528 5.05 2.915h.006a2.06 2.06 0 00.28-1.04v-3.855a.637.637 0 00-.636-.636z" fill="#00EAD1"></path><path d="M22.06 17.996l-5.05-2.915L6.34 21.242l4.27 2.465s.016.006.022.012a2.102 2.102 0 002.093 0c.006-.003.016-.006.022-.012l8.538-4.93c.003 0 .006-.003.01-.006.321-.183.589-.45.775-.772h-.006l-.004-.003z" fill="#00CEC9"></path><path d="M11.672 11.998l-5.336 3.083-1.444.832-3.605 2.083H1.28c.173.303.416.555.709.738l.078.044.016.01.02.012 4.232 2.442 10.671-6.161-5.335-3.082z" fill="#00EAD1"></path><path d="M12.74.29c-.1-.06-.208-.107-.315-.148-.02-.006-.038-.016-.057-.022a2.121 2.121 0 00-.7-.12c-.233 0-.457.038-.668.11l-.031.01a2.196 2.196 0 00-.372.17L2.068 5.222s-.003 0-.006.003c-.324.183-.592.451-.781.773h.006l5.049 2.918L17.01 2.758 12.74.29z" fill="#7347FF"></path><path d="M1.287 6.001H1.28A2.06 2.06 0 001 7.041v9.915c0 .378.1.735.28 1.043h.007l5.049-2.918V8.919l-5.05-2.918z" fill="#0423DA"></path></svg>`,
  hunyuan: String.raw`<svg height="1em" style="flex:none;line-height:1" viewBox="0 0 24 24" width="1em" xmlns="http://www.w3.org/2000/svg"><title>Hunyuan</title><circle cx="12" cy="12" fill="#0055E9" r="12"></circle><path d="M12 0c.518 0 1.028.033 1.528.096A6.188 6.188 0 0112.12 12.28l-.12.001c-2.99 0-5.242 2.179-5.554 5.11-.223 2.086.353 4.412 2.242 6.146C3.672 22.1 0 17.479 0 12 0 5.373 5.373 0 12 0z" fill="#A8DFF5"></path><path d="M5.286 5a2.438 2.438 0 01.682 3.38c-3.962 5.966-3.215 10.743 2.648 15.136C3.636 22.056 0 17.452 0 12c0-1.787.39-3.482 1.09-5.006.253-.435.525-.872.817-1.311A2.438 2.438 0 015.286 5z" fill="#0055E9"></path><path d="M12.98.04c.272.021.543.053.81.093.583.106 1.117.254 1.538.44 6.638 2.927 8.07 10.052 1.748 15.642a4.125 4.125 0 01-5.822-.358c-1.51-1.706-1.3-4.184.357-5.822.858-.848 3.108-1.223 4.045-2.441 1.257-1.634 2.122-6.009-2.523-7.506L12.98.039z" fill="#00BCFF"></path><path d="M13.528.096A6.187 6.187 0 0112 12.281a5.75 5.75 0 00-1.71.255c.147-.905.595-1.784 1.321-2.501.858-.848 3.108-1.223 4.045-2.441 1.27-1.651 2.14-6.104-2.676-7.554.184.014.367.033.548.056z" fill="#ECECEE"></path></svg>`,
  siliconflow: String.raw`<svg height="1em" style="flex:none;line-height:1" viewBox="0 0 24 24" width="1em" xmlns="http://www.w3.org/2000/svg"><title>SiliconCloud</title><path clip-rule="evenodd" d="M22.956 6.521H12.522c-.577 0-1.044.468-1.044 1.044v3.13c0 .577-.466 1.044-1.043 1.044H1.044c-.577 0-1.044.467-1.044 1.044v4.174C0 17.533.467 18 1.044 18h10.434c.577 0 1.044-.467 1.044-1.043v-3.13c0-.578.466-1.044 1.043-1.044h9.391c.577 0 1.044-.467 1.044-1.044V7.565c0-.576-.467-1.044-1.044-1.044z" fill="#6E29F6" fill-rule="evenodd"></path></svg>`,
  openai: String.raw`<svg fill="currentColor" fill-rule="evenodd" height="1em" style="flex:none;line-height:1" viewBox="0 0 24 24" width="1em" xmlns="http://www.w3.org/2000/svg"><title>OpenAI</title><path d="M9.205 8.658v-2.26c0-.19.072-.333.238-.428l4.543-2.616c.619-.357 1.356-.523 2.117-.523 2.854 0 4.662 2.212 4.662 4.566 0 .167 0 .357-.024.547l-4.71-2.759a.797.797 0 00-.856 0l-5.97 3.473zm10.609 8.8V12.06c0-.333-.143-.57-.429-.737l-5.97-3.473 1.95-1.118a.433.433 0 01.476 0l4.543 2.617c1.309.76 2.189 2.378 2.189 3.948 0 1.808-1.07 3.473-2.76 4.163zM7.802 12.703l-1.95-1.142c-.167-.095-.239-.238-.239-.428V5.899c0-2.545 1.95-4.472 4.591-4.472 1 0 1.927.333 2.712.928L8.23 5.067c-.285.166-.428.404-.428.737v6.898zM12 15.128l-2.795-1.57v-3.33L12 8.658l2.795 1.57v3.33L12 15.128zm1.796 7.23c-1 0-1.927-.332-2.712-.927l4.686-2.712c.285-.166.428-.404.428-.737v-6.898l1.974 1.142c.167.095.238.238.238.428v5.233c0 2.545-1.974 4.472-4.614 4.472zm-5.637-5.303l-4.544-2.617c-1.308-.761-2.188-2.378-2.188-3.948A4.482 4.482 0 014.21 6.327v5.423c0 .333.143.571.428.738l5.947 3.449-1.95 1.118a.432.432 0 01-.476 0zm-.262 3.9c-2.688 0-4.662-2.021-4.662-4.519 0-.19.024-.38.047-.57l4.686 2.71c.286.167.571.167.856 0l5.97-3.448v2.26c0 .19-.07.333-.237.428l-4.543 2.616c-.619.357-1.356.523-2.117.523zm5.899 2.83a5.947 5.947 0 005.827-4.756C22.287 18.339 24 15.84 24 13.296c0-1.665-.713-3.282-1.998-4.448.119-.5.19-.999.19-1.498 0-3.401-2.759-5.947-5.946-5.947-.642 0-1.26.095-1.88.31A5.962 5.962 0 0010.205 0a5.947 5.947 0 00-5.827 4.757C1.713 5.447 0 7.945 0 10.49c0 1.666.713 3.283 1.998 4.448-.119.5-.19 1-.19 1.499 0 3.401 2.759 5.946 5.946 5.946.642 0 1.26-.095 1.88-.309a5.96 5.96 0 004.162 1.713z"></path></svg>`,
  xai: String.raw`<svg fill="currentColor" fill-rule="evenodd" height="1em" style="flex:none;line-height:1" viewBox="0 0 24 24" width="1em" xmlns="http://www.w3.org/2000/svg"><title>Grok</title><path d="M6.469 8.776L16.512 23h-4.464L2.005 8.776H6.47zm-.004 7.9l2.233 3.164L6.467 23H2l4.465-6.324zM22 2.582V23h-3.659V7.764L22 2.582zM22 1l-9.952 14.095-2.233-3.163L17.533 1H22z"></path></svg>`,
  gemini: String.raw`<svg height="1em" style="flex:none;line-height:1" viewBox="0 0 24 24" width="1em" xmlns="http://www.w3.org/2000/svg"><title>Gemini</title><path d="M20.616 10.835a14.147 14.147 0 01-4.45-3.001 14.111 14.111 0 01-3.678-6.452.503.503 0 00-.975 0 14.134 14.134 0 01-3.679 6.452 14.155 14.155 0 01-4.45 3.001c-.65.28-1.318.505-2.002.678a.502.502 0 000 .975c.684.172 1.35.397 2.002.677a14.147 14.147 0 014.45 3.001 14.112 14.112 0 013.679 6.453.502.502 0 00.975 0c.172-.685.397-1.351.677-2.003a14.145 14.145 0 013.001-4.45 14.113 14.113 0 016.453-3.678.503.503 0 000-.975 13.245 13.245 0 01-2.003-.678z" fill="#3186FF"></path><path d="M20.616 10.835a14.147 14.147 0 01-4.45-3.001 14.111 14.111 0 01-3.678-6.452.503.503 0 00-.975 0 14.134 14.134 0 01-3.679 6.452 14.155 14.155 0 01-4.45 3.001c-.65.28-1.318.505-2.002.678a.502.502 0 000 .975c.684.172 1.35.397 2.002.677a14.147 14.147 0 014.45 3.001 14.112 14.112 0 013.679 6.453.502.502 0 00.975 0c.172-.685.397-1.351.677-2.003a14.145 14.145 0 013.001-4.45 14.113 14.113 0 016.453-3.678.503.503 0 000-.975 13.245 13.245 0 01-2.003-.678z" fill="url(#lobe-icons-gemini-0-_R_0_)"></path><path d="M20.616 10.835a14.147 14.147 0 01-4.45-3.001 14.111 14.111 0 01-3.678-6.452.503.503 0 00-.975 0 14.134 14.134 0 01-3.679 6.452 14.155 14.155 0 01-4.45 3.001c-.65.28-1.318.505-2.002.678a.502.502 0 000 .975c.684.172 1.35.397 2.002.677a14.147 14.147 0 014.45 3.001 14.112 14.112 0 013.679 6.453.502.502 0 00.975 0c.172-.685.397-1.351.677-2.003a14.145 14.145 0 013.001-4.45 14.113 14.113 0 016.453-3.678.503.503 0 000-.975 13.245 13.245 0 01-2.003-.678z" fill="url(#lobe-icons-gemini-1-_R_0_)"></path><path d="M20.616 10.835a14.147 14.147 0 01-4.45-3.001 14.111 14.111 0 01-3.678-6.452.503.503 0 00-.975 0 14.134 14.134 0 01-3.679 6.452 14.155 14.155 0 01-4.45 3.001c-.65.28-1.318.505-2.002.678a.502.502 0 000 .975c.684.172 1.35.397 2.002.677a14.147 14.147 0 014.45 3.001 14.112 14.112 0 013.679 6.453.502.502 0 00.975 0c.172-.685.397-1.351.677-2.003a14.145 14.145 0 013.001-4.45 14.113 14.113 0 016.453-3.678.503.503 0 000-.975 13.245 13.245 0 01-2.003-.678z" fill="url(#lobe-icons-gemini-2-_R_0_)"></path><defs><linearGradient gradientUnits="userSpaceOnUse" id="lobe-icons-gemini-0-_R_0_" x1="7" x2="11" y1="15.5" y2="12"><stop stop-color="#08B962"></stop><stop offset="1" stop-color="#08B962" stop-opacity="0"></stop></linearGradient><linearGradient gradientUnits="userSpaceOnUse" id="lobe-icons-gemini-1-_R_0_" x1="8" x2="11.5" y1="5.5" y2="11"><stop stop-color="#F94543"></stop><stop offset="1" stop-color="#F94543" stop-opacity="0"></stop></linearGradient><linearGradient gradientUnits="userSpaceOnUse" id="lobe-icons-gemini-2-_R_0_" x1="3.5" x2="17.5" y1="13.5" y2="12"><stop stop-color="#FABC12"></stop><stop offset=".46" stop-color="#FABC12" stop-opacity="0"></stop></linearGradient></defs></svg>`,
  openrouter: String.raw`<?xml version="1.0" encoding="UTF-8"?><svg id="Layer_1" xmlns="http://www.w3.org/2000/svg" version="1.1" xmlns:xlink="http://www.w3.org/1999/xlink" viewBox="0 0 300 300">  <!-- Generator: Adobe Illustrator 29.2.1, SVG Export Plug-In . SVG Version: 2.1.0 Build 116)  -->  <defs>    <style>      .st0 {        fill: none;      }      .st1 {        stroke-width: 52.7px;      }      .st1, .st2 {        stroke: #000;        stroke-miterlimit: 2.3;      }      .st2 {        stroke-width: .6px;      }      .st3 {        clip-path: url(#clippath);      }    </style>    <clipPath id="clippath">      <rect class="st0" width="300" height="300"/>    </clipPath>  </defs>  <g class="st3">    <g>      <path class="st1" d="M1.8,145.9c8.8,0,42.8-7.6,60.4-17.5s17.6-10,53.9-35.7c46-32.6,78.5-21.7,131.8-21.7"/>      <path class="st2" d="M299.4,71.2l-90.1,52V19.2l90.1,52Z"/>      <path class="st1" d="M0,145.9c8.8,0,42.8,7.6,60.4,17.5s17.6,10,53.9,35.7c46,32.6,78.5,21.7,131.8,21.7"/>      <path class="st2" d="M297.7,220.6l-90.1-52v104l90.1-52Z"/>    </g>  </g></svg>`,
  together: String.raw`<svg height="1em" style="flex:none;line-height:1" viewBox="0 0 24 24" width="1em" xmlns="http://www.w3.org/2000/svg"><title>together.ai</title><path d="M23.197 4.503A6 6 0 0015 2.307a5.973 5.973 0 00-2.995 4.933l5.996.008v.515h-5.996c.039.937.298 1.87.8 2.74a6 6 0 1010.39-6z" fill="#EF2CC1"></path><path d="M.805 4.5A6 6 0 003 12.697a5.972 5.972 0 005.77.127L5.779 7.627l.446-.257 2.997 5.192A6 6 0 10.804 4.5z" fill="#CAAEF5"></path><path d="M12 23.894a6 6 0 005.999-6c0-2.13-1.1-3.996-2.775-5.06l-3.005 5.189-.444-.258 2.997-5.192A6 6 0 1012 23.894z" fill="#FC4C02"></path></svg>`,
  stability: String.raw`<svg height="1em" style="flex:none;line-height:1" viewBox="0 0 24 24" width="1em" xmlns="http://www.w3.org/2000/svg"><title>Stability</title><path d="M7.223 21c4.252 0 7.018-2.22 7.018-5.56 0-2.59-1.682-4.236-4.69-4.918l-1.93-.571c-1.694-.375-2.683-.825-2.45-1.975.194-.957.773-1.497 2.122-1.497 4.285 0 5.873 1.497 5.873 1.497v-3.6S11.62 3 7.293 3C3.213 3 1 5.07 1 8.273c0 2.59 1.534 4.097 4.645 4.812l.334.083c.473.144 1.112.335 1.916.572 1.59.375 1.999.773 1.999 1.966 0 1.09-1.15 1.71-2.67 1.71C2.841 17.416 1 15.231 1 15.231v3.989S2.152 21 7.223 21z" fill="url(#lobe-icons-stability-_R_0_)"></path><path d="M20.374 20.73c1.505 0 2.626-1.073 2.626-2.526 0-1.484-1.089-2.526-2.626-2.526-1.505 0-2.594 1.042-2.594 2.526 0 1.484 1.089 2.526 2.594 2.526z" fill="#E80000"></path><defs><linearGradient id="lobe-icons-stability-_R_0_" x1="50%" x2="50%" y1="0%" y2="100%"><stop offset="0%" stop-color="#9D39FF"></stop><stop offset="100%" stop-color="#A380FF"></stop></linearGradient></defs></svg>`,
  replicate: String.raw`<svg fill="currentColor" fill-rule="evenodd" height="1em" style="flex:none;line-height:1" viewBox="0 0 24 24" width="1em" xmlns="http://www.w3.org/2000/svg"><title>Replicate</title><path d="M22 10.552v2.26h-7.932V22H11.54V10.552H22zM22 2v2.264H4.528V22H2V2h20zm0 4.276V8.54H9.296V22H6.768V6.276H22z"></path></svg>`,
  fal: String.raw`<svg height="1em" style="flex:none;line-height:1" viewBox="0 0 24 24" width="1em" xmlns="http://www.w3.org/2000/svg"><title>Fal</title><path clip-rule="evenodd" d="M15.477 0c.415 0 .749.338.788.752a7.775 7.775 0 006.985 6.984c.413.04.752.373.752.788v6.952c0 .415-.338.748-.752.788a7.775 7.775 0 00-6.985 6.984c-.04.414-.373.752-.788.752H8.525c-.416 0-.749-.338-.789-.752a7.775 7.775 0 00-6.984-6.984c-.414-.04-.752-.373-.752-.788V8.524c0-.415.338-.748.752-.788A7.775 7.775 0 007.736.752C7.776.338 8.11 0 8.526 0h6.95zM4.819 11.98a7.226 7.226 0 007.223 7.23 7.226 7.226 0 007.223-7.23c0-3.994-3.234-7.23-7.223-7.23a7.227 7.227 0 00-7.223 7.23z" fill="#EC0648" fill-rule="evenodd"></path></svg>`,
  novelai: String.raw`<svg fill="currentColor" fill-rule="evenodd" height="1em" style="flex:none;line-height:1" viewBox="0 0 24 24" width="1em" xmlns="http://www.w3.org/2000/svg"><title>NovelAI</title><path clip-rule="evenodd" d="M5.861 18.918c-.829-1.368-1.838-2.504-3.04-3.289a.74.74 0 01-.18-1.045C4.817 11.764 8.199 4.378 9.97.359c.264-.601 1.17-.4 1.17.256v10.71a2.719 2.719 0 00-1.35 3.611l-3.935 3.982h.006zm.871 1.678c.415.924.763 1.92 1.04 2.948a.605.605 0 00.582.456h7.748a.61.61 0 00.583-.456 19.585 19.585 0 011.039-2.948l-2.06-2.085-1.718 1.738c.042.158.066.323.066.493 0 .997-.799 1.805-1.784 1.805a1.795 1.795 0 01-1.784-1.805c0-.997.799-1.806 1.784-1.806.15 0 .3.019.438.055l1.736-1.757-.979-.99a2.68 2.68 0 01-2.378 0l-4.3 4.352h-.013zm11.863-1.678c.829-1.368 1.838-2.504 3.04-3.289a.74.74 0 00.18-1.045C19.64 11.764 16.257 4.378 14.485.359c-.264-.601-1.17-.4-1.17.256v10.71a2.719 2.719 0 011.35 3.611l3.935 3.982h-.006z"></path></svg>`,
  pollinations: String.raw`<svg fill="currentColor" fill-rule="evenodd" height="1em" style="flex:none;line-height:1" viewBox="0 0 24 24" width="1em" xmlns="http://www.w3.org/2000/svg"><title>Pollinations</title><path d="M11.823 22.145c.127.192.217.402.276.627.099.336.037.713-.377.725-.279.028-.506-.126-.54-.397-.066-.39.105-.75.299-1.083l.011-.018c.025-.037.057-.073.095-.078h.008c.074-.007.159.122.228.224zm1.596-1.247c.75.31.95 1.246-.084 1.256h-.015c-.52.017-.906-.472-.587-.92.15-.212.417-.42.686-.336zm-3.989-.594c.256.033.512.1.762.16l.037.011c.21.058.458.11.55.297.26.585-.47 1.093-.976 1.103h-.028v-.001c-.413.01-.809-.126-.942-.535-.11-.28-.085-.603.128-.827l.014-.015c.117-.124.282-.212.455-.193zm6.094.237v.014c-.004.302-.148.608-.42.751-.186.093-.417-.01-.588-.15-.171-.147-.283-.356-.382-.568l-.04-.087c-.193-.405.088-.552.405-.627l.04-.01c.058-.012.116-.022.173-.032l.042-.008c.578-.105.792.15.77.717zM2.827 2.991c1.15.86 2.286 1.734 3.376 2.67 2.476 2.166 3.346 5.568 3.452 8.766.048 1.103.108 2.205.199 3.306l.004.04c.019.182.078.563.25.522l.007-.003c.057-.04.086-.123.109-.192.114-.336.194-.693.323-1.026.09-.216.204-.344.377-.411.3-.12.702-.062.87.246.037.05.073.123.11.202l.036.078.02.044.015.03.013.026.013.026c.1.189.223.344.42.264.117-.059.221-.19.319-.283.2-.22.505-.292.713-.053.524.616.5 1.486 0 2.106-.451.585-1.182.7-1.862.586l-.054-.01c-.972-.162-1.555-.96-2.015-1.779l-.03-.055a141.48 141.48 0 00-1.583-2.577l-.03-.045c-.116-.165-.264-.35-.43-.445-.07-.015-.006.127.009.173.467 1.253 1.07 2.425 1.961 3.427l.011.02c.086.168-.045.122-.19.041l-.016-.01-.027-.015-.019-.011a3.561 3.561 0 01-.126-.082l-.075-.05a4.532 4.532 0 01-.78-.67c-.772-.87-1.42-1.838-2.054-2.816l-.375-.58-.165-.255a32.793 32.793 0 00-1.11-1.623c-.415-.567-.89-1.092-1.298-1.666-.774-1.071-1.251-2.312-1.519-3.61-.137-.56-.297-1.114-.438-1.672l-.06-.24c-.094-.38-.166-.784-.129-1.173.083-.894.815-1.97 1.778-1.222zm18.27 14.434c-1.048 1.176-3.299 2.527-4.609 2.154l.002-.002c.014-.019.125-.043.177-.055.838-.192 1.555-.639 2.285-1.058.556-.295 1.048-.682 1.525-1.1l.04-.032c.106-.089.223-.18.352-.214.226-.053.428.11.228.307zM2.012 11.4c1.647.403 2.589 1.718 3.455 3.08l.108.17.226.358c.25.398.502.79.77 1.155.213.305.442.598.666.894.048.058.115.21.05.216h-.011c-.051 0-.127-.062-.172-.106a41.465 41.465 0 01-.727-.698l-.24-.236a26.247 26.247 0 00-1.103-1.032c-.165-.079-.093.137-.027.238.187.286.463.497.695.747.353.352.711.7 1.094 1.018.805.66 1.68 1.232 2.534 1.832l.056.042c.099.074.211.172.205.28-.005.288-1.397.287-1.663.275H7.92c-1.797-.073-3.27-1.012-4.66-2.055l-.138-.105-.097-.073a68.65 68.65 0 01-.287-.22l-.501-.387c-.286-.224-.573-.443-.848-.681C.464 15.3.032 14.098.01 12.882c-.117-1.32.826-1.809 2.003-1.482zm20.708.695l.064.014c.369.078.673.288.899.618.253.37.387.827.28 1.26-.266.87-.806 1.621-1.446 2.26-.15.147-.309.283-.47.418-.178.135-.345.331-.571.376-.19.034-.402-.135-.597-.129-.158 0-.29.092-.41.193-.806.767-1.78 1.286-2.772 1.765l-.186.089-.186.089-.248.117-.017.007c-.189.076-.786.402-.87.234l-.004-.007c-.034-.07.03-.211.091-.298.968-1.244 1.618-2.666 2.246-4.097l.213-.486.255-.576.123-.26c.19-.4.397-.807.726-1.098.77-.65 1.924-.691 2.88-.49zM21.197 4.78c.161.335.22.69.327 1.054.022.084.04.171.04.257v.012a.977.977 0 01-.027.217l-.073.3a7.983 7.983 0 01-.331 1.104c-.32.797-.632 1.597-.942 2.399l-.373.962c-.688 1.776-1.381 3.551-2.15 5.292-.453.953-1.084 1.814-1.791 2.59-.197.227-.453.404-.777.323-.51-.124-.59-.456-.416-.918.187-.546.42-1.08.567-1.636.286-1.186.382-2.408.2-3.628-.094-.72-.458-.813-.943-1.199a.586.586 0 01-.207-.52c.034-.337.158-.684.264-1.01l.015-.046c.353-1.092 1.013-2.015 1.707-2.912l.08-.103.08-.103.162-.206c.12-.154.241-.308.36-.463.222-.296.529-.5.84-.688.48-.32.792-.816 1.258-1.146.566-.437 1.708-.666 2.13.068zM11.21 18.728c.007.54.965.728.996.052v-.013c.037-.614-.95-.599-.996-.04zm-5.78-.884h-.002c.8.623 1.737 1.182 2.757 1.33 0-.02-.09-.059-.123-.076-.876-.411-1.752-.862-2.632-1.254zM.76 14.145l.009.02c.88 1.917 2.523 3.067 4.354 3.903l.055.026.001-.001-.253-.159-.152-.095-.1-.064-.096-.06c-1.466-.93-2.883-1.934-3.767-3.51l-.049-.088c-.048-.083-.047-.07-.002.028zm14.154-1.55c.293.401.325.933.331 1.411v.013a7.8 7.8 0 01-.267 1.831c-.028.081-.05.171-.074.261l-.011.042-.012.04c-.052.18-.122.351-.274.444-.317.166-.444-.222-.414-.482.028-1 .078-2.002.128-3 .016-.199.013-.403.06-.6.02-.077.055-.143.106-.173.163-.077.33.093.427.212zm1.373-9.036c.609.393.956 1.003 1.052 1.716l.005.034a.666.666 0 01-.184.569c-2.37 2.286-3.416 5.563-3.605 8.805l-.026.204c-.045.34-.094.68-.165 1.014-.09.377-.438.46-.66.124-.112-.17-.122-.388-.138-.587a98.335 98.335 0 01-.098-1.872c-.044-.646.108-.898.588-1.298.259-.263.3-.595.232-.955l-.022-.102c-.077-.352-.167-.715-.4-.996-.362-.432-1.06-.554-1.495-.158-.556.515-.644 1.344-.361 2.021l.01.025c.232.546.445 1.108.533 1.695l.009.061c.064.427.05.867-.01 1.293l-.013.096c-.026.193-.042.423-.163.554-.089.1-.257.129-.389.082-.173-.055-.201-.263-.203-.427-.002-.637-.154-1.246-.32-1.852l-.084-.304a17.057 17.057 0 01-.174-.669l-.22-.949c-.2-.87-.396-1.742-.565-2.62-.504-1.985.138-3.798 1.852-4.934.37-.228.792-.434 1.236-.434.573-.004 1.156.34 1.4.88.082.188.093.394.086.597V5.2c-.031.816-.071 1.633-.11 2.45l-.02.412-.013.274c-.023.458-.042.915-.036 1.374.003.113-.005.24.016.347.01.047.023.07.037.06l.003-.001-.002-.002c.028-.024.05-.149.054-.208.019-.184.038-.369.054-.553.102-1.29.162-2.582.28-3.87.075-.899.953-2.621 2.03-1.925zM1.84 3.237c-.33.095-.365.509-.32.804l.02.167c.045.39.099.78.187 1.16l.054.224c.05.203.093.407.078.617-.03.253-.088.499-.007.746.177.7.449 1.363.78 1.999l.014.02c.107.15.073-.046.033-.135l-.195-.482c-.065-.16-.13-.321-.19-.483l-.082-.217c-.165-.446-.307-.895-.203-1.38.082-.268.08-.537-.037-.796-.228-.605-.363-1.25-.23-1.89.23-.935 1.874.88 2.082 1.23.205.29.379.614.512.948.257.655.505 1.304.743 1.964.849 2.276 1.312 4.665 1.713 7.065l.001.001a1.37 1.37 0 00-.011-.274l-.002-.012c-.07-.573-.135-1.15-.209-1.722-.245-2.102-.837-4.132-1.562-6.113l-.037-.103a6.717 6.717 0 00-1.063-1.937l-.023-.027C3.506 4.15 2.44 3.075 1.84 3.237zm5.688 10.665c.119.666.373.617.964.656h.013c.317.03.503-.115.559-.422l.003-.019c.146-.84-.385-1.915-1.262-2.068-.781-.079-.347 1.417-.277 1.853zm.67-1.185c.214.21.4.555.353.899l-.003.011c-.066.216-.397.167-.52.054a.392.392 0 01-.088-.172c-.07-.245-.134-.507-.127-.764.023-.264.264-.158.385-.028zm4.026-2.251c.4.147.491.734.273 1.078-.328.499-1.009.373-.966-.299v-.015c.006-.369.274-.886.693-.764zm7.163-5.23v.01c-.014.173.01.355.028.529.148 1.259.17 2.518-.015 3.775-.04.28-.093.555-.15.832-.024.175-.108.41-.094.571l.002.002c.01.009.036-.032.063-.101.054-.14.092-.3.126-.448.364-1.723.499-3.504.304-5.255-.075-.246-.25-.12-.264.085zm-.962.684c.271.565.321 1.175.35 1.784l.011.278c.008.172.016.342.03.511h.001c.14-.862.114-1.766-.35-2.544l-.02-.035c-.053-.084-.064-.09-.022.006zm2.225-.994c-.021.01-.02.095-.024.133-.027.705-.073 1.37-.086 2.033h.001l.054-.243c.124-.57.231-1.16.103-1.79l-.009-.036c-.01-.04-.023-.09-.039-.097zm-12.524-2.2c.281.257.521.567.68.917.282.646-.196 1.064-.811 1.063h-.032c-.55.015-1.096-.403-1.18-.955l-.002-.02c-.11-.691.705-1.576 1.345-1.005zm5.76-1.494l.007.012c.094.15.17.315.247.475l.017.036c.064.136.131.253.098.395l-.002.01v.001l-.017.064c-.037.139-.087.302-.187.404-.227.264-.684.22-.867-.073l-.009-.015c-.239-.394-.148-1.039.19-1.344.147-.133.41-.141.523.035zM20.337.5c.96.022.681 1.21-.15 1.16a.568.568 0 01-.493-.65c.035-.33.279-.505.61-.51h.033z"></path></svg>`,
};

inlineProviderLogos.newapi = String.raw`<svg height="1em" style="flex:none;line-height:1" viewBox="0 0 24 24" width="1em" xmlns="http://www.w3.org/2000/svg"><title>New API</title><path d="M23.078 16.34c-.506 1.323-1.198 2.519-2.117 3.562-2.378 2.696-5.374 4.057-8.971 4.098 1.886-.779 3.454-1.973 4.625-3.639a10.148 10.148 0 001.626-3.677c.217-.98.33-1.955.282-2.942-.048-1.018-.152-1.601-.484-2.565-.386-1.12-.915-2.16-1.627-3.089-.883-1.154-1.876-1.87-2.9-2.779-.995-.88-2.19-2.623-1.059-3.754.384-.384.997-.59 1.838-.621 2.478-.09 5.011 1.636 6.597 3.453.75.86 1.38 1.798 1.865 2.837.486 1.041.814 2.122.978 3.246.133.915.117 1.441.092 2.365a10.82 10.82 0 01-.73 3.582z" fill="#F85EAD"></path><path d="M11.86.01C9.964.856 8.396 2.05 7.225 3.716a10.148 10.148 0 00-1.626 3.678c-.217.979-.33 1.601-.283 2.941.049 1.018.154 1.601.486 2.565.385 1.12.914 2.16 1.626 3.088.883 1.154 1.876 1.872 2.9 2.78.995.88 2.19 2.622 1.059 3.753-.385.385-.997.591-1.838.622-2.478.089-5.011-1.636-6.597-3.454a11.591 11.591 0 01-1.865-2.837 11.591 11.591 0 01-.978-3.246c-.133-.914-.117-1.44-.091-2.364.034-1.225.284-2.416.73-3.582.504-1.323 1.197-2.52 2.116-3.562C5.241 1.402 8.238.04 11.835 0z" fill="#11F5EF"></path><path d="m8.721 11.903 2.455-.708.72-2.48a.066.066 0 01.127.002l.58 2.26c.776.437 1.65.755 2.622.956a.05.05 0 01.004.094l-2.382.709a.163.163 0 00-.109.108l-.72 2.444a.034.034 0 01-.065.003l-.713-2.395a.183.183 0 00-.128-.128l-2.39-.705a.084.084 0 01.003-.16z" fill="#C738FB"></path></svg>`;

const providerProfiles = {
  gitee: { name: 'Gitee AI', url: 'https://ai.gitee.com/v1', logo: inlineProviderLogos.gitee },
  volcengine: { name: '火山方舟', url: 'https://ark.cn-beijing.volces.com/api/v3', logo: inlineProviderLogos.volcengine },
  qianfan: { name: '百度千帆', url: 'https://qianfan.baidubce.com/v2', logo: inlineProviderLogos.qianfan },
  aliyun: { name: '阿里云百炼', url: 'https://dashscope.aliyuncs.com/api/v1', logo: inlineProviderLogos.aliyun },
  hunyuan: { name: '腾讯混元', url: 'https://tokenhub.tencentmaas.com/v1/api/image', logo: inlineProviderLogos.hunyuan },
  siliconflow: { name: '硅基流动', url: 'https://api.siliconflow.com/v1', logo: inlineProviderLogos.siliconflow },
  openai: { name: 'OpenAI（官方/兼容）', url: 'https://api.openai.com/v1', logo: inlineProviderLogos.openai },
  xai: { name: 'xAI', url: 'https://api.x.ai/v1', logo: inlineProviderLogos.xai },
  gemini: { name: 'Google Gemini', url: 'https://generativelanguage.googleapis.com/v1beta', logo: inlineProviderLogos.gemini },
  openrouter: { name: 'OpenRouter', url: 'https://openrouter.ai/api/v1', logo: inlineProviderLogos.openrouter },
  together: { name: 'Together AI', url: 'https://api.together.ai/v1', logo: inlineProviderLogos.together },
  stability: { name: 'Stability AI', url: 'https://api.stability.ai', logo: inlineProviderLogos.stability },
  replicate: { name: 'Replicate', url: 'https://api.replicate.com/v1', logo: inlineProviderLogos.replicate },
  fal: { name: 'fal.ai', url: 'https://fal.run', logo: inlineProviderLogos.fal },
  novelai: { name: 'NovelAI', url: 'https://image.novelai.net', logo: inlineProviderLogos.novelai },
  pollinations: { name: 'Pollinations', url: 'https://gen.pollinations.ai/v1', logo: inlineProviderLogos.pollinations },
  newapi: { name: 'New API（自建/公益/中转）', url: '', logo: inlineProviderLogos.newapi },
};

function defaultProviderName(profile) {
  return String(profile?.name || '').trim().replace(/\s+/gu, '_').replace(/[\\/]/g, '_');
}

function renderProviderPicker() {
  const type = $('#type').value;
  const selected = providerProfiles[type] || providerProfiles.gitee;
  $('#type-selected-logo').innerHTML = selected.logo;
  $('#type-selected-label').textContent = selected.name;
  $('#newapi-base-url-hint').classList.toggle('hidden', type !== 'newapi');
  $('#type-menu').innerHTML = Object.entries(providerProfiles).map(([value, profile]) => `
    <button class="provider-picker-option" type="button" role="option" data-provider-type="${value}" aria-selected="${value === type}">
      <span class="provider-picker-logo" aria-hidden="true">${profile.logo}</span>
      <span>${escapeHTML(profile.name)}</span>
    </button>`).join('');
}

function openProviderPicker() {
  const picker = $('#provider-picker');
  picker.classList.add('open');
  $('#type-menu').classList.remove('hidden');
  $('#type-trigger').setAttribute('aria-expanded', 'true');
}

function closeProviderPicker() {
  const picker = $('#provider-picker');
  picker.classList.remove('open');
  $('#type-menu').classList.add('hidden');
  $('#type-trigger').setAttribute('aria-expanded', 'false');
}

function chooseProviderType(providerType) {
  if (!providerProfiles[providerType]) return;
  $('#type').value = providerType;
  autoURL();
  closeProviderPicker();
}

function masterKey() {
  return localStorage.getItem(KEY) || '';
}

const mcpConnection = {
  url: `${location.origin}/mcp`,
  auth: `Authorization: Bearer ${masterKey()}`,
  authVisible: false,
};

function renderMCPConnection() {
  $('#mcp-url').textContent = mcpConnection.url;
  $('#mcp-auth').textContent = mcpConnection.authVisible
    ? mcpConnection.auth
    : 'Authorization: Bearer ••••••••••••';
  const toggle = $('#toggle-mcp-auth');
  toggle.textContent = mcpConnection.authVisible ? '隐藏' : '显示';
  toggle.setAttribute('aria-label', `${toggle.textContent}认证请求头`);
}

async function copyText(value, successMessage) {
  try {
    await navigator.clipboard.writeText(value);
  } catch {
    const input = document.createElement('textarea');
    input.value = value;
    input.setAttribute('readonly', '');
    input.style.position = 'fixed';
    input.style.opacity = '0';
    document.body.appendChild(input);
    input.select();
    document.execCommand('copy');
    input.remove();
  }
  notify(successMessage);
}

async function request(method, path, body) {
  const options = { method, headers: { Authorization: `Bearer ${masterKey()}` } };
  if (body !== undefined) {
    options.headers['Content-Type'] = 'application/json';
    options.body = JSON.stringify(body);
  }
  const response = await fetch(path, options);
  const data = await response.json().catch(() => ({}));
  if (response.status === 401) {
    localStorage.removeItem(KEY);
    location.replace('/login');
    throw new Error('登录已失效');
  }
  if (!response.ok) throw new Error(data.error || '请求失败');
  return data;
}

function notify(message) {
  const element = $('#toast');
  element.textContent = message;
  element.classList.remove('hidden');
  setTimeout(() => element.classList.add('hidden'), 2800);
}

function showTestOutput(title, value, isError = false) {
  $('#test-output-title').textContent = title;
  $('#test-output-content').textContent = typeof value === 'string' ? value : JSON.stringify(value, null, 2);
  $('#test-output').classList.toggle('error', isError);
  $('#test-output').classList.remove('hidden');
}

function clearTestOutput() {
  $('#test-output').classList.add('hidden');
  $('#test-output').classList.remove('error');
  $('#test-output-content').textContent = '';
}

function parseModels(value) {
  return Array.isArray(value) ? value : [];
}

function escapeHTML(value) {
  return String(value ?? '').replace(
    /[&<>'"]/g,
    (character) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', "'": '&#39;', '"': '&quot;' })[character],
  );
}

function render() {
  const root = $('#providers');
  if (!state.providers.length) {
    root.innerHTML = '<div class="empty">还没有渠道，点击右上角添加第一个图片渠道。</div>';
    return;
  }
  root.innerHTML = state.providers.map((provider) => `<article class="card">
    <div class="card-head">
      <div class="provider-identity">
        ${providerProfiles[provider.provider_type]?.logo ? `<span class="provider-logo" aria-hidden="true">${providerProfiles[provider.provider_type].logo}</span>` : ''}
        <div><h2>${escapeHTML(provider.name)}</h2><span class="tag">${escapeHTML(providerProfiles[provider.provider_type]?.name || provider.provider_type)}</span></div>
      </div>
      <span class="status ${provider.is_active ? 'on' : 'off'}">${provider.is_active ? '已启用' : '已停用'}</span>
    </div>
    <div class="url" title="${escapeHTML(provider.base_url)}">${escapeHTML(provider.base_url)}</div>
    <div class="models">${(provider.model_records || []).map((model) => `<span class="model" title="真实 model_id: ${escapeHTML(model.model_id)}；来源: ${escapeHTML(model.source)}">${escapeHTML(model.id)} · ${model.enabled ? '启用' : '禁用'} · ${model.deleted_at ? '已删除' : '未删除'}${model.alias ? ` · 别名 ${escapeHTML(model.alias)}` : ''}${model.deleted_at ? `<button class="icon-btn" data-model-restore="${model.record_id}">恢复</button>` : `<button class="icon-btn" data-model-edit="${model.record_id}" data-model-enabled="${model.enabled}" data-model-alias="${escapeHTML(model.alias || '')}">别名</button><button class="icon-btn" data-model-toggle="${model.record_id}" data-model-enabled="${model.enabled}" data-model-alias="${escapeHTML(model.alias || '')}">${model.enabled ? '禁用' : '启用'}</button><button class="icon-btn" data-model-delete="${model.record_id}">删除</button>`}</span>`).join('') || parseModels(provider.models).map((model) => `<span class="model">${escapeHTML(model)}</span>`).join('') || '<span class="hint">暂无模型</span>'}</div>
    <div class="card-foot">
      <span class="hint">${provider.api_key_configured ? 'API Key 已配置' : '未配置 API Key'}</span>
      <div class="card-actions">
        <button class="icon-btn" data-action="edit" data-id="${provider.id}">编辑</button>
        <button class="icon-btn" data-action="delete" data-id="${provider.id}">删除</button>
      </div>
    </div>
  </article>`).join('');
}

async function load() {
  state.providers = await request('GET', '/api/providers');
  render();
}

function openModal(provider = null) {
  state.editing = provider;
  state.models = provider
    ? (provider.model_records || []).filter((model) => !model.deleted_at).map((model) => model.model_id)
    : [];
  state.availableModels = [];
  state.modelsFetched = false;
  $('#modal-title').textContent = provider ? '编辑渠道' : '添加渠道';
  const providerType = provider?.provider_type || 'gitee';
  const profile = providerProfiles[providerType] || providerProfiles.gitee;
  $('#name').value = provider?.name || defaultProviderName(profile);
  $('#type').value = providerType;
  renderProviderPicker();
  $('#url').value = provider?.base_url || profile.url;
  $('#api-key').value = '';
  $('#api-key').placeholder = provider ? '留空则保留现有 Key' : '请输入渠道 API Key';
  $('#active').checked = provider ? provider.is_active : true;
  $('#test-model').value = state.models[0] || '';
  clearTestOutput();
  $('#model-search').value = '';
  $('#model-search').disabled = true;
  $('#model-fetch-status').textContent = '拉取后可按任意模型名称搜索，不再自动过滤。';
  renderModels();
  renderModelResults();
  $('#modal').classList.remove('hidden');
}

function renderModels() {
  $('#selected-count').textContent = state.models.length;
  $('#model-list').innerHTML = state.models.map(
    (model, index) => `<span class="model-chip">${escapeHTML(model)}<button type="button" data-remove-model="${index}" aria-label="移除 ${escapeHTML(model)}">×</button></span>`,
  ).join('') || '<span class="hint">尚未选择模型。可从上游列表搜索，或手动添加。</span>';
}

function renderModelResults() {
  const root = $('#model-results');
  if (!state.modelsFetched) {
    root.classList.add('hidden');
    root.innerHTML = '';
    return;
  }

  const query = $('#model-search').value.trim().toLocaleLowerCase();
  const matches = state.availableModels.filter(
    (model) => !query || model.toLocaleLowerCase().includes(query),
  );
  const selected = new Set(state.models);
  root.classList.remove('hidden');
  root.innerHTML = matches.map((model) => {
    const index = state.availableModels.indexOf(model);
    const isSelected = selected.has(model);
    return `<button type="button" class="model-option${isSelected ? ' selected' : ''}" data-available-model="${index}" ${isSelected ? 'disabled' : ''}>
      <span>${escapeHTML(model)}</span><span class="model-option-action">${isSelected ? '已添加' : '添加'}</span>
    </button>`;
  }).join('') || '<div class="model-results-empty">没有匹配的模型</div>';

  $('#model-fetch-status').textContent = `共 ${state.availableModels.length} 个模型，当前匹配 ${matches.length} 个`;
}

function addModel(model) {
  const value = model.trim();
  if (value && !state.models.includes(value)) {
    state.models.push(value);
    renderModels();
    renderModelResults();
  }
}

function closeModal() {
  closeProviderPicker();
  $('#modal').classList.add('hidden');
}

function autoURL() {
  const profile = providerProfiles[$('#type').value];
  renderProviderPicker();
  if (!state.editing && profile) {
    $('#name').value = defaultProviderName(profile);
    $('#url').value = profile.url;
  }
  state.availableModels = [];
  state.modelsFetched = false;
  $('#model-search').value = '';
  $('#model-search').disabled = true;
  renderModelResults();
}

async function fetchModels() {
  const button = $('#fetch-models');
  button.disabled = true;
  try {
    const data = state.editing
      ? await request('POST', `/api/providers/${state.editing.id}/models/refresh`, {
          base_url: $('#url').value,
          api_key: $('#api-key').value,
          provider_type: $('#type').value,
        })
      : await request('POST', '/api/providers/models/preview', {
          base_url: $('#url').value,
          api_key: $('#api-key').value,
          provider_type: $('#type').value,
        });
    state.availableModels = parseModels(data.models);
    state.modelsFetched = true;
    $('#model-search').disabled = false;
    renderModelResults();
    $('#model-search').focus();
    notify(data.message);
  } catch (error) {
    notify(error.message);
  } finally {
    button.disabled = false;
  }
}

async function testModel() {
  const button = $('#test-model-button');
  const model = $('#test-model').value.trim();
  if (!model) {
    showTestOutput('测试失败', '请先输入要测试的模型 ID。', true);
    return;
  }
  button.disabled = true;
  clearTestOutput();
  try {
    const result = await request('POST', '/api/providers/test', {
	      provider_id: state.editing?.id,
      base_url: $('#url').value.trim(),
      api_key: $('#api-key').value,
      provider_type: $('#type').value,
      model,
      size: '1024x1024',
    });
    showTestOutput('测试结果', result);
    notify('模型测试完成');
  } catch (error) {
    showTestOutput('测试报错', { error: error.message }, true);
    notify('模型测试失败');
  } finally {
    button.disabled = false;
  }
}

async function save() {
  if (!state.editing && !state.models.length) {
    notify('请至少选择或手动添加一个模型');
    return;
  }
  const input = {
    name: $('#name').value.trim(),
    provider_type: $('#type').value,
    base_url: $('#url').value.trim(),
    api_key: $('#api-key').value,
    is_active: $('#active').checked,
  };
  if (!state.editing) input.models = state.models;
  const button = $('#save');
  button.disabled = true;
  try {
    await request(
      state.editing ? 'PUT' : 'POST',
      state.editing ? `/api/providers/${state.editing.id}` : '/api/providers',
      input,
    );
    if (state.editing) {
      const records = state.editing.model_records || [];
      const liveByID = new Map(records.filter((model) => !model.deleted_at).map((model) => [model.model_id, model]));
      for (const modelID of state.models.filter((modelID) => !liveByID.has(modelID))) {
        await request('POST', `/api/providers/${state.editing.id}/models`, { model_id: modelID, source: 'manual', enabled: true });
      }
      for (const [modelID, record] of liveByID) {
        if (!state.models.includes(modelID)) await request('DELETE', `/api/models/${record.record_id}`);
      }
    }
    closeModal();
    await load();
    notify('渠道已保存');
  } catch (error) {
    notify(error.message);
  } finally {
    button.disabled = false;
  }
}

async function removeProvider(id) {
  if (!confirm('确定删除这个渠道吗？')) return;
  try {
    await request('DELETE', `/api/providers/${id}`);
    await load();
    notify('渠道已删除');
  } catch (error) {
    notify(error.message);
  }
}

document.addEventListener('click', (event) => {
  if (!event.target.closest('#provider-picker')) closeProviderPicker();

  const copy = event.target.closest('[data-copy]');
  if (copy) {
    const isAuth = copy.dataset.copy === 'auth';
    copyText(
      isAuth ? mcpConnection.auth : mcpConnection.url,
      isAuth ? '认证请求头已复制' : 'MCP 地址已复制',
    );
  }

  const action = event.target.closest('[data-action]');
  if (action) {
    const provider = state.providers.find((item) => item.id === Number(action.dataset.id));
    if (action.dataset.action === 'edit') openModal(provider);
    else removeProvider(provider.id);
  }

  const modelEdit = event.target.closest('[data-model-edit]');
  if (modelEdit) {
    const alias = prompt('用户别名（可选，留空恢复真实 model_id）', modelEdit.dataset.modelAlias || '');
    if (alias === null) return;
    request('PUT', `/api/models/${modelEdit.dataset.modelEdit}`, { model_alias: alias, enabled: modelEdit.dataset.modelEnabled === 'true' })
      .then(load).then(() => notify('模型别名已更新')).catch((error) => notify(error.message));
  }
  const modelToggle = event.target.closest('[data-model-toggle]');
  if (modelToggle) request('PUT', `/api/models/${modelToggle.dataset.modelToggle}`, { model_alias: modelToggle.dataset.modelAlias, enabled: modelToggle.dataset.modelEnabled !== 'true' }).then(load).catch((error) => notify(error.message));
  const modelDelete = event.target.closest('[data-model-delete]');
  if (modelDelete && confirm('确定删除这个模型吗？')) request('DELETE', `/api/models/${modelDelete.dataset.modelDelete}`).then(load).catch((error) => notify(error.message));
  const modelRestore = event.target.closest('[data-model-restore]');
  if (modelRestore) request('POST', `/api/models/${modelRestore.dataset.modelRestore}/restore`).then(load).catch((error) => notify(error.message));

  const remove = event.target.closest('[data-remove-model]');
  if (remove) {
    state.models.splice(Number(remove.dataset.removeModel), 1);
    renderModels();
    renderModelResults();
  }

  const available = event.target.closest('[data-available-model]');
  if (available) addModel(state.availableModels[Number(available.dataset.availableModel)]);
});

$('#add-provider').addEventListener('click', () => openModal());
$('#type-trigger').addEventListener('click', (event) => {
  event.stopPropagation();
  if ($('#provider-picker').classList.contains('open')) closeProviderPicker();
  else openProviderPicker();
});
$('#type-menu').addEventListener('click', (event) => {
  const option = event.target.closest('[data-provider-type]');
  if (option) chooseProviderType(option.dataset.providerType);
});
$('#type-trigger').addEventListener('keydown', (event) => {
  if (event.key === 'ArrowDown' || event.key === 'ArrowUp') {
    event.preventDefault();
    openProviderPicker();
    const options = [...$('#type-menu').querySelectorAll('[data-provider-type]')];
    const selectedIndex = options.findIndex((option) => option.dataset.providerType === $('#type').value);
    options[Math.max(0, selectedIndex + (event.key === 'ArrowDown' ? 1 : -1))]?.focus();
  }
});
$('#type-menu').addEventListener('keydown', (event) => {
  if (event.key === 'Escape') {
    closeProviderPicker();
    $('#type-trigger').focus();
  }
});
$('#toggle-mcp-auth').addEventListener('click', () => {
  mcpConnection.authVisible = !mcpConnection.authVisible;
  renderMCPConnection();
});
$('#close-modal').addEventListener('click', closeModal);
$('#cancel').addEventListener('click', closeModal);
$('#type').addEventListener('change', autoURL);
$('#fetch-models').addEventListener('click', fetchModels);
$('#test-model-button').addEventListener('click', testModel);
$('#copy-test-output').addEventListener('click', () => copyText(
  $('#test-output-content').textContent,
  '测试内容已复制',
));
$('#model-search').addEventListener('input', renderModelResults);
$('#save').addEventListener('click', save);
$('#logout').addEventListener('click', () => {
  localStorage.removeItem(KEY);
  location.replace('/login');
});
$('#add-model').addEventListener('click', () => {
  const input = $('#new-model');
  addModel(input.value);
  input.value = '';
});
$('#new-model').addEventListener('keydown', (event) => {
  if (event.key === 'Enter') {
    event.preventDefault();
    $('#add-model').click();
  }
});

renderProviderPicker();
renderMCPConnection();
load().catch((error) => notify(error.message));
