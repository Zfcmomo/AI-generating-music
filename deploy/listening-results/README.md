# 试听结果接收服务

试听入口保持：https://zfcmomo.github.io/music-ab-test/

后台：https://music-listening-results.music-listening-results.workers.dev/admin

管理员口令保存在本目录 `.admin-token`（隐藏文件，未提交到任何仓库）。打开后台后复制该文件中的口令，点“查看／刷新结果”；可统一下载 JSON 或逐题 CSV。不要把口令发给听者。Cloudflare 控制台也可直接查看专用 D1 数据库 `music-listening-results` 的 `submissions` 表。

## 听者操作

12 题作答完成后点击“提交结果”，看到“提交成功”及回执即可，无需再导出文件。答案和待提交记录保存在原浏览器本地；失败可重试，同一个 submission_id 不会重复计数。已完成旧版测试的人可刷新同一链接补提交，不必重听。无痕浏览、清除站点数据、换设备/浏览器可能丢失本地记录。

接口按冻结构建 `5971fd4f23` 的 12 题映射验证、补齐方法标签，不接受浏览器伪造的方法名。数据包括代号、选择、作答时间及服务器收件时间，不额外存储 IP。管理口令通过 Worker Secret 保存，只有受保护的管理 API 能读取结果；公共网页不含口令。

## 实现与验证

- Worker：`src/worker.js`；D1 表结构：`schema.sql`；映射：`src/trial-map.json`。
- 客户端：`reports/pages/submission.js`，公开配置 `submission-config.json`。
- `node --test`：9 项测试，包含真实本地 SQLite 保存、防重复、错误重试、管理员授权、CSV 导出及已有答案恢复。
- `wrangler deploy --dry-run` 打包通过，实际 Worker 已部署。
- `live-check.json`：真实网络提交、防重复、受保护查询及 CSV 均通过。测试记录已清除，清除后数据库计数为 0。
- 当前使用账号已有免费方案；没有开通付费订阅。网络可用性仍以听者实际网络为准，失败时可重试或使用备用导出。

新增构建/更换题目后必须同步服务端 trial-map 和接受的 build，否则会拒绝新版本。不要重置当前 BUILD 来解决网页缓存，否则会使旧答案失去关联。当前公开文件变更提交为 `17212bf`。
