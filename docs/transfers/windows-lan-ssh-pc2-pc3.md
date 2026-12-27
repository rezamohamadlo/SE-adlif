# Reconnect to PC2 and PC3 over Windows OpenSSH

This runbook records the setup and fixes verified from PC1 on 26–27 December 2026. Use it for terminal access, artifact transfer and connection debugging. The current addresses, domain accounts, checkout paths, and verified fingerprints are in `seadlif-lan.psd1` under PC1's `$env:USERPROFILE\.ssh`. Keep that inventory with the PC1 account. The two workers used PowerShell 5.1, the project's `.ven` environment and an RTX 4090.

| Worker | What resolved the login | Last project check |
| --- | --- | --- |
| PC2 | An account-and-source-specific `AuthorizedKeysFile` selected the personal key file ahead of the default administrators block. | Project and CUDA verified over SSH. Completed-result transfers worked through the absolute SFTP server executable. |
| PC3 | Corporate DNS and Netlogon recovered first. When the domain account resolved, OpenSSH selected the shared administrators file. The same personal-key configuration then enabled login. | Project and CUDA verified over SSH. The CIFAR10-DVS archive and native 128×128 cache were missing from the checkout. |

## Reconnect from PC1

Open PowerShell on PC1 and set `$peer` to `PC2` or `PC3` in the connection setup. The TCP check should show the PC1 source address recorded in the inventory. Keep host-key verification enabled. A changed host key requires a new comparison with the fingerprint displayed on the worker's trusted console. [OpenSSH client configuration](https://man.openbsd.org/ssh_config)

```powershell
$sshDir = Join-Path $env:USERPROFILE '.ssh'
$lan = Import-PowerShellDataFile -LiteralPath (Join-Path $sshDir 'seadlif-lan.psd1')
$peer = $lan.Peers.PC2
$ssh = Join-Path $env:WINDIR 'System32\OpenSSH\ssh.exe'
$identity = Join-Path $sshDir $lan.IdentityFile
$remotePowerShell = [IO.Path]::Combine($peer.WindowsDirectory, 'System32\WindowsPowerShell\v1.0\powershell.exe')

Test-NetConnection -ComputerName $peer.Address -Port 22
& $ssh -t -o 'BatchMode=yes' -o 'IdentitiesOnly=yes' -o 'StrictHostKeyChecking=yes' `
    -o 'HostKeyAlgorithms=ssh-ed25519' -o 'GlobalKnownHostsFile=NUL' `
    -o "UserKnownHostsFile=~/.ssh/$($peer.KnownHostsFile)" -o 'ConnectTimeout=10' `
    -o 'ServerAliveInterval=15' -o 'ServerAliveCountMax=3' `
    -b $lan.Pc1SourceAddress -i $identity -l $peer.UserPrincipalName $peer.Address `
    $remotePowerShell -NoProfile
```

On the worker, paste its checkout path from the inventory. This check reads the account, Git revision and CUDA device. It uses absolute Windows tool paths where the SSH session's `PATH` is incomplete.

```powershell
[Security.Principal.WindowsIdentity]::GetCurrent().Name
$env:COMPUTERNAME
$checkout = Read-Host 'Checkout path from the PC1 inventory'
Set-Location -LiteralPath $checkout
$git = Join-Path $env:ProgramFiles 'Git\cmd\git.exe'
if (!(Test-Path -LiteralPath $git)) { $git = (Get-Command git.exe -ErrorAction Stop).Source }
& $git rev-parse --short HEAD
$python = '.\.ven\Scripts\python.exe'
if (!(Test-Path -LiteralPath $python)) { $python = '.\.venv\Scripts\python.exe' }
& $python -c 'import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name() if torch.cuda.is_available() else None)'
```

Check the required data and checkpoints and use the experiment's preflight mode before scheduling work. Login and CUDA checks can pass while ignored data or weights are missing. Training follows the project's execution policy.

## Rebuild the worker setup

### Restore the listener and verify the host key

On the worker, open administrator PowerShell. Use `Get-NetIPConfiguration`, `Get-NetConnectionProfile` and `Get-Service sshd` to check the active interface, network profile and listener. Install the OpenSSH Server capability if it is missing. During the original install, Windows Update progress was visible in the CBS log while PowerShell waited. [Microsoft's Windows OpenSSH setup guide](https://learn.microsoft.com/windows-server/administration/openssh/openssh_install_firstuse)

```powershell
Get-WindowsCapability -Online -Name 'OpenSSH.Server~~~~0.0.1.0'
# Use only when the capability state is NotPresent.
Add-WindowsCapability -Online -Name 'OpenSSH.Server~~~~0.0.1.0'
# If installation is still running, use this in a second window.
Get-Content -LiteralPath "$env:WINDIR\Logs\CBS\CBS.log" -Tail 20
```

Limit the worker's inbound TCP 22 rule to PC1's active LAN address. The original PC3 rule specified PC1's Ethernet address while the connection used Wi-Fi. Check the source address again after changing interfaces or IPs.

```powershell
$pc1Source = Read-Host 'PC1 source address from the inventory'
$rule = 'OpenSSH-Server-In-TCP'
if (Get-NetFirewallRule -Name $rule -ErrorAction SilentlyContinue) {
    Set-NetFirewallRule -Name $rule -Enabled True -Profile Domain,Private -RemoteAddress $pc1Source
} else {
    New-NetFirewallRule -Name $rule -DisplayName 'OpenSSH from PC1' `
        -Direction Inbound -Action Allow -Protocol TCP -LocalPort 22 `
        -Profile Domain,Private -RemoteAddress $pc1Source
}
Start-Service sshd
Get-Service sshd
& "$env:WINDIR\System32\OpenSSH\ssh-keygen.exe" -lf "$env:ProgramData\ssh\ssh_host_ed25519_key.pub"
```

On PC1, load the variables from the reconnect section. For a missing pin, scan the public host key and compare its fingerprint with the worker's trusted console before writing the file. If a pinned key differs, investigate the change first. [OpenSSH host authentication](https://man.openbsd.org/ssh#VERIFYING_HOST_KEYS)

```powershell
$keyscan = Join-Path $env:WINDIR 'System32\OpenSSH\ssh-keyscan.exe'
$keygen = Join-Path $env:WINDIR 'System32\OpenSSH\ssh-keygen.exe'
$pin = Join-Path $sshDir $peer.KnownHostsFile
$scanned = @(& $keyscan -T 6 -t ed25519 $peer.Address 2>$null |
    Where-Object { $_ -match '^\S+ ssh-ed25519 \S+$' })
if ($scanned.Count -ne 1) { throw 'Expected one ED25519 host key' }
$consoleFingerprint = Read-Host 'SHA256 fingerprint shown on the worker console'
$scannedFingerprint = ($scanned[0] | & $keygen -lf -) -split '\s+'
if ($scannedFingerprint[1] -cne $consoleFingerprint) { throw 'Host fingerprint mismatch' }
if (Test-Path -LiteralPath $pin) { throw 'Pin exists. Review it before changing it.' }
Set-Content -LiteralPath $pin -Value $scanned[0] -Encoding ASCII
```

### Verify the login account and key file

On the worker, check the account with the absolute `whoami.exe` path. Sign into Windows as the intended account before identifying its profile and installing PC1's public key. Put the key from PC1's `.pub` file in that account's `.ssh\authorized_keys` as one line. The key on PC3 used the `from="PC1-source-IP"` option to restrict its source. Preserve existing entries and keep PC1's private key on PC1. Compare the client public-key fingerprint with `ssh-keygen -lf` on PC1 and the worker's `authorized_keys`. [Microsoft's Windows key-authentication guide](https://learn.microsoft.com/windows-server/administration/openssh/openssh_keymanagement)

To restore a missing key entry, run this on the worker as the intended Windows account. Paste the single ED25519 public key line from PC1.

```powershell
$pc1Source = Read-Host 'PC1 source address from the inventory'
$publicKey = (Read-Host 'PC1 ED25519 public key line').Trim()
if ($publicKey -notmatch '^ssh-ed25519 [A-Za-z0-9+/=]+(?: [^\r\n]*)?$') { throw 'Expected an ED25519 public key' }
$profileSsh = Join-Path $env:USERPROFILE '.ssh'
$authorizedKeys = Join-Path $profileSsh 'authorized_keys'
$entry = 'from="{0}" {1}' -f $pc1Source, $publicKey
New-Item -ItemType Directory -Path $profileSsh -Force | Out-Null
if (!(Test-Path -LiteralPath $authorizedKeys) -or (Get-Content -LiteralPath $authorizedKeys) -notcontains $entry) {
    Add-Content -LiteralPath $authorizedKeys -Encoding ASCII -Value ("`r`n" + $entry)
}
```

In administrator PowerShell on the worker, use the login UPN and the actual PC1 source address when evaluating the server configuration. If Windows is failing to resolve the account, follow the domain checks below and rerun this check after it recovers.

```powershell
$upn = (& "$env:WINDIR\System32\whoami.exe" /upn).Trim().ToLowerInvariant()
$samAccount = [Security.Principal.WindowsIdentity]::GetCurrent().Name.ToLowerInvariant()
$keyFile = (Join-Path $env:USERPROFILE '.ssh\authorized_keys').Replace('\', '/')
$pc1Source = Read-Host 'PC1 source address from the inventory'
$connection = "user=$upn,host=$env:COMPUTERNAME,addr=$pc1Source"
$sshd = Join-Path $env:WINDIR 'System32\OpenSSH\sshd.exe'
& $sshd -T -C $connection | Select-String '^(authorizedkeysfile|pubkeyauthentication|strictmodes)\b'
Get-Acl -LiteralPath $keyFile | Format-List Owner,AccessToString
& "$env:WINDIR\System32\OpenSSH\ssh-keygen.exe" -lf $keyFile
```

Run the next block only if `sshd -T` selects `__PROGRAMDATA__/ssh/administrators_authorized_keys` and the personal file has the correct key. Use the same elevated session under the intended Windows account and restart SSH while the worker is idle. This is the change used on both machines. It inserts a narrow account and source match before the default `Match Group administrators`, checks the candidate syntax and effective key path, then backs up the live config before restarting `sshd`. If the service fails to start after the edit, restore that backup from the local console and start the service. [Microsoft's Windows OpenSSH configuration guide](https://learn.microsoft.com/windows-server/administration/openssh/openssh_server_configuration)

```powershell
$ErrorActionPreference = 'Stop'
if (!(Test-Path -LiteralPath $keyFile)) { throw 'The verified personal key file is missing' }
$config = Join-Path $env:ProgramData 'ssh\sshd_config'
$live = & $sshd -T -C $connection
if ($LASTEXITCODE -ne 0 -or $live -notcontains 'authorizedkeysfile __PROGRAMDATA__/ssh/administrators_authorized_keys') {
    throw 'The live settings do not select the default administrator key file'
}
$text = [IO.File]::ReadAllText($config)
$marker = [regex]::Match($text, '(?im)^[ \t]*Match[ \t]+Group[ \t]+administrators\b')
if (!$marker.Success) { throw 'Could not find the default administrators block' }
$upnPattern = $upn.Replace('@', '?')
$block = "Match User $samAccount,$upnPattern Address $pc1Source`r`n    AuthorizedKeysFile `"$keyFile`"`r`n`r`n"
$updated = $text.Insert($marker.Index, $block)
$stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
$candidate = "$config.seadlif-$stamp.pending"
$backup = "$config.seadlif-$stamp.bak"
[IO.File]::WriteAllText($candidate, $updated)
& $sshd -t -f $candidate
if ($LASTEXITCODE -ne 0) { throw 'Candidate configuration did not pass validation' }
$effective = & $sshd -T -f $candidate -C $connection
if ($LASTEXITCODE -ne 0 -or $effective -notcontains "authorizedkeysfile $keyFile") {
    throw 'Candidate configuration did not select the personal key file'
}
Copy-Item -LiteralPath $config -Destination $backup
[IO.File]::WriteAllText($config, $updated)
Restart-Service sshd
$effective | Select-String '^authorizedkeysfile\b'
Get-Service sshd
```

## Diagnose failures

| Symptom | Next check |
| --- | --- |
| TCP 22 refused or timed out | Confirm the worker address, `sshd` service and active firewall profile. Compare the source address with the rule. |
| Host key verification failed | Compare the pinned ED25519 fingerprint with the worker's trusted console. Investigate an unexpected change before updating the pin. |
| `Invalid user` in `OpenSSH/Operational` | Check Active Directory DNS discovery, the Netlogon secure channel and controller reachability before editing `authorized_keys`. |
| `Permission denied (publickey)` for a recognized account | Compare the client fingerprint, check the effective `AuthorizedKeysFile` with the actual source address, and inspect its owner and ACL. Rerun `sshd -T` after a domain repair. |
| Banner timeout, reset, or authenticated channel delay | Verify TCP 22 and retry the key-pinned client. PC2 had intermittent failures opening new sessions while an existing training session kept running. Use the authenticated Paramiko fallback below when native SSH is unreliable. |
| SSH works but SFTP ends with EOF | Check the effective `Subsystem` entry and the server executable path. On PC2, starting the installed SFTP server by absolute path on an authenticated channel worked. |

On the affected worker, compare the SSH event timestamp with the latest attempt. For a domain failure, use the domain and corporate DNS values from the inventory. PC3's Wi-Fi router DNS did not return the AD service record. The corporate resolver did. After switching PC3 to the approved resolver, discovery recovered first. An SSH login was possible after Netlogon returned `NERR_Success`, TCP 445 worked, and the personal key path was selected. If `ERROR_NO_LOGON_SERVERS` or a failed secure-channel test persists, check access to the corporate network with IT. [Microsoft's domain connectivity diagnostics](https://learn.microsoft.com/troubleshoot/windows-server/active-directory/domain-join-networking-errors) · [Microsoft's secure-channel test](https://learn.microsoft.com/powershell/module/microsoft.powershell.management/test-computersecurechannel)

```powershell
$domain = Read-Host 'AD DNS domain from the inventory'
$dns = Read-Host 'Corporate DNS resolver from the inventory'
$controller = Read-Host 'Domain controller address from the inventory'
Get-DnsClientServerAddress -AddressFamily IPv4
Resolve-DnsName -Name "_ldap._tcp.dc._msdcs.$domain" -Type SRV -Server $dns -DnsOnly
& "$env:WINDIR\System32\nltest.exe" "/dsgetdc:$domain" /force
& "$env:WINDIR\System32\nltest.exe" "/sc_query:$domain"
Test-NetConnection -ComputerName $controller -Port 445
Test-ComputerSecureChannel -Verbose
Get-WinEvent -LogName 'OpenSSH/Operational' -MaxEvents 8 | Format-List TimeCreated,Message
```

### Paramiko fallback on PC1

The original helper used Paramiko 4.0.0 installed into a temporary directory on PC1. Run from the PC1 checkout with the variables in [Reconnect from PC1](#reconnect-from-pc1) set. If the temporary dependency folder is missing, recreate it with the project's Python using `pip --target`. The probe retries a missing SSH banner. Host-key and authentication failures require checking the corresponding settings. [Paramiko client API](https://docs.paramiko.org/en/stable/api/client.html)

```powershell
$env:SEADLIF_SSH_LIBS = Join-Path $env:TEMP 'seadlif-lan-20261226\python_libs'
# If the dependency folder is missing, run this once.
# .\.venv\Scripts\python.exe -m pip install --target $env:SEADLIF_SSH_LIBS paramiko==4.0.0
$env:SEADLIF_SSH_HOST = $peer.Address
$env:SEADLIF_SSH_USER = $peer.UserPrincipalName
$env:SEADLIF_SSH_SOURCE = $lan.Pc1SourceAddress
$env:SEADLIF_SSH_PIN = Join-Path $sshDir $peer.KnownHostsFile
$env:SEADLIF_SSH_KEY = $identity
$env:SEADLIF_SSH_WHOAMI = [IO.Path]::Combine($peer.WindowsDirectory, 'System32\whoami.exe')
@'
import logging
import os
import socket
import sys
import time

sys.path.insert(0, os.environ['SEADLIF_SSH_LIBS'])
import paramiko

def verify_identity():
    host = os.environ['SEADLIF_SSH_HOST']
    source = os.environ['SEADLIF_SSH_SOURCE']
    with socket.create_connection((host, 22), timeout=5, source_address=(source, 0)) as sock, paramiko.SSHClient() as client:
        client.load_host_keys(os.environ['SEADLIF_SSH_PIN'])
        client.set_missing_host_key_policy(paramiko.RejectPolicy())
        client.connect(host, sock=sock, username=os.environ['SEADLIF_SSH_USER'],
                       key_filename=os.environ['SEADLIF_SSH_KEY'], look_for_keys=False,
                       allow_agent=False, banner_timeout=15, auth_timeout=55, channel_timeout=45)
        client.get_transport().set_keepalive(15)
        _, stdout, stderr = client.exec_command(os.environ['SEADLIF_SSH_WHOAMI'], timeout=60)
        print(stdout.read().decode(errors='replace'), end='')
        print(stderr.read().decode(errors='replace'), end='', file=sys.stderr)
        return stdout.channel.recv_exit_status()

transport_log = logging.getLogger('paramiko.transport')
transport_log.addHandler(logging.NullHandler())
transport_log.propagate = False
for attempt in range(3):
    try:
        raise SystemExit(verify_identity())
    except paramiko.SSHException as error:
        if not str(error).startswith('Error reading SSH protocol banner') or attempt == 2:
            raise SystemExit(str(error))
        print('SSH banner timed out. Retrying in three seconds.', file=sys.stderr, flush=True)
        time.sleep(3)
'@ | .\.venv\Scripts\python.exe -
```

For the PC2 SFTP fallback, resolve `sftp-server.exe` from the worker's Windows directory under `System32\OpenSSH`. Pass its absolute path to `channel.exec_command` on a session from the verified SSH transport, then wrap that channel in `paramiko.SFTPClient(channel)`. Keep the connection open for repeated transfers when new handshakes are intermittent. Use Git for versioned project files. Use SFTP for ignored datasets, caches, checkpoints or logs, preserving relative paths and checking SHA-256 before accepting a copy. [Paramiko SFTP API](https://docs.paramiko.org/en/stable/api/sftp.html)

On PC2, a training child started by `Start-Process` disappeared when the initial SSH command closed. The verified overnight launches kept their SSH channel open, redirected output to per-run logs, and confirmed progress from completed epochs. When reconnecting to a running worker, check the process list and recent log entries before considering any resume. [Overnight search and verification](../experiments/cifar10dvs-convnext-six-head-search-v1.md)
