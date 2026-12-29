// Windows entry point for the loopback-only WSL workbench.
const http = require("node:http");
const { BlockList } = require("node:net");

const host = "192.168.2.107";
const port = 8765;
const lan = new BlockList();
lan.addSubnet("192.168.2.0", 24);

const server = http.createServer((req, res) => {
  if (!lan.check(req.socket.remoteAddress) || req.headers.host !== `${host}:${port}`) {
    res.writeHead(403).end();
    return;
  }
  if (!["GET", "HEAD"].includes(req.method) || !req.url.startsWith("/")) {
    res.writeHead(405).end();
    return;
  }
  const upstream = http.request({
    hostname: "127.0.0.1", port, method: req.method, path: req.url,
    headers: req.headers.range ? { Range: req.headers.range } : {},
  }, response => {
    res.writeHead(response.statusCode, response.headers);
    response.on("error", error => res.destroy(error));
    response.pipe(res);
  });
  upstream.on("error", error => {
    console.error(error.message);
    if (res.headersSent) res.destroy(error);
    else res.writeHead(502).end("WSL workbench unavailable");
  });
  res.on("close", () => upstream.destroy());
  upstream.end();
});

server.listen(port, host, () => console.log(`http://${host}:${port}/`));
