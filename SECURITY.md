# Security

Local Video MCP runs as a local stdio server with the permissions of the account that starts it. Trust the MCP client, the FFmpeg binaries and the server configuration. The server has no network listener. The MCP client can forward returned results to its configured provider.

Set VIDEO_MCP_ALLOWED_ROOTS to dedicated directories containing only media you intend to share with the MCP client. Restrict write access to trusted accounts. The server rejects network paths, Windows device paths, alternate data streams, symbolic links and junctions. FFmpeg inputs use a protocol and format allow-list. The server writes generated artifacts inside its project cache by default. Voice enhancement supports an explicit WAV export under the allowed roots.

Path checks and decoder restrictions are application controls. A process with write access to a trusted directory can replace a file between validation and opening. Native media decoders run with the server account's permissions. Use OS isolation for untrusted media and directories writable by other users. Keep FFmpeg current and protect the cache, which may contain frames, metadata and transcripts.

Report suspected vulnerabilities privately using GitHub's private vulnerability reporting feature when enabled. Share a minimal description and synthetic evidence. Keep personal media and credentials out of reports.
