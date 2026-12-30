"""Exercise the Railway controller without sending credentials or creating resources."""

import json
import subprocess

import pytest

from ops.railway import (
    BRANCH,
    DB,
    GQL,
    MOUNT,
    PROJECT,
    REPO,
    WEB,
    WORKER,
    Failure,
    Railway,
    RailwayCLI,
    provision,
)

ZONE = "region-fixture"


def edges(items):
    return {"edges": [{"node": v} for v in items]}


class Cloud:
    def __init__(self):
        self.execute = False
        self.actions = []
        self.project = None
        self.services = {}
        self.volumes = []
        self.backups = []
        self.domain = []
        self.tcp = []
        self.public = False
        self.access = True
        self.branch = BRANCH
        self.secret = {}

    def call(self, cmd, **p):
        if GQL[cmd].startswith("mutation"):
            assert self.execute
            self.actions.append(cmd)
        if cmd == "scope":
            return {"workspaces": [dict(id="w")]}
        if cmd == "workspace":
            return dict(name="test")
        if cmd == "projects":
            return edges([self.project] if self.project else [])
        if cmd == "source":
            return dict(hasAccess=self.access, isPublic=False)
        if cmd == "create":
            assert p["input"]["isPublic"] is False
            self.project = dict(id="p", name=PROJECT)
            return self.project
        if cmd == "info":
            return dict(
                **self.project,
                isPublic=self.public,
                workspaceId="w",
                workspace=getattr(self, "workspace", None),
                prDeploys=False,
                environments=edges([dict(id="e")]),
                services=edges([dict(id=k, name=k) for k in self.services]),
            )
        if cmd == "regions":
            return [dict(name=ZONE, region="City")]
        if cmd == "placement":
            return {"config": {"services": getattr(self, "placement", {})}}
        if cmd == "service":
            k = p["input"]["name"]
            self.services[k] = dict(region=ZONE, source=None, latestDeployment=None)
            self.secret[k] = {}
            return dict(id=k)
        if cmd == "instance":
            return self.services[p["sid"]]
        if cmd == "update":
            self.services[p["sid"]].update(p["input"])
            return True
        if cmd == "link":
            self.services[p["id"]].update(source=p["input"], latestDeployment=dict(status="SUCCESS"))
            return dict(id=p["id"])
        if cmd == "triggers":
            if getattr(self, "manual", False):
                return edges([])
            return edges([dict(branch=self.branch, repository=REPO)])
        if cmd == "volumes":
            return {"volumeInstances": edges(self.volumes)}
        if cmd == "volume":
            self.volumes.append(dict(id="v", serviceId=DB, mountPath=MOUNT, region=ZONE))
            return dict(id="v")
        if cmd == "backups":
            return self.backups
        if cmd == "protect":
            self.backups = [dict(kind=k) for k in p["kinds"]]
            return True
        if cmd == "domains":
            return dict(serviceDomains=self.domain if p["sid"] == WEB else [], customDomains=[])
        if cmd == "tcp":
            return self.tcp
        if cmd == "domain":
            assert p["input"]["serviceId"] == WEB
            self.domain.append(dict(domain="fixture.invalid", targetPort=8080))
            return self.domain[0]
        if cmd == "vars":
            return self.secret[p["sid"]]
        if cmd == "set":
            z = p["input"]
            assert z["skipDeploys"] and not z["replace"]
            self.secret[z["serviceId"]].update(z["variables"])
            return True
        raise AssertionError(cmd)


def deployed():
    cloud = Cloud()
    provision(cloud, None, None, ZONE)
    assert not cloud.actions and not cloud.project
    cloud.execute = True
    provision(cloud, None, None, ZONE)
    cloud.actions.clear()
    return cloud


def test_preflight_safety():
    with pytest.raises(Failure, match="Read-only"):
        Railway("fixture").call("create")
    cloud = Cloud()
    cloud.execute = True
    cloud.access = False
    with pytest.raises(Failure, match="GitHub app"):
        provision(cloud, None, None, ZONE)
    assert not cloud.actions


def test_idempotent_provision_and_readonly_verification(monkeypatch, capsys):
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "123456:" + "T" * 35)
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "123456")
    cloud = deployed()
    provision(cloud, None, None, ZONE)
    cloud.execute = False
    provision(cloud, "w", "p", ZONE, verify=True)
    assert not cloud.actions and set(cloud.services) == {DB, WEB, WORKER}
    w, d = cloud.secret[WORKER], cloud.secret[WEB]
    assert w["TELEGRAM_CHAT_ID"] == "123456"
    assert w["PAPER_RUN"] == d["PAPER_RUN"]
    assert d["DASHBOARD_ORIGIN"] == "https://fixture.invalid"
    assert not set(d) & {"DATABASE_URL", "TELEGRAM_BOT_TOKEN", "RAILWAY_API_TOKEN", "DB_READER_PASSWORD"}
    assert w["DB_READER_PASSWORD"] not in d["DASHBOARD_DATABASE_URL"]
    assert d["DASHBOARD_PASSWORD"] not in w.values()
    output = capsys.readouterr().out
    for secret in (
        d["DASHBOARD_PASSWORD"],
        w["DB_READER_PASSWORD"],
        w["TELEGRAM_BOT_TOKEN"],
        cloud.secret[DB]["POSTGRES_PASSWORD"],
    ):
        assert secret not in output


@pytest.mark.parametrize(
    "event",
    [
        "public",
        "tcp",
        "branch",
        "pgdata",
        "missing-volume",
        "excess-access",
        "runs",
        "no-backup",
        "suspended",
    ],
)
def test_unsafe_projects_stop_without_changes(event):
    cloud = deployed()
    if event == "public":
        cloud.public = True
    if event == "tcp":
        cloud.tcp = [dict(id="public-proxy")]
    if event == "branch":
        cloud.branch = "main"
    if event == "pgdata":
        cloud.secret[DB]["PGDATA"] = "/unrelated"
    if event == "missing-volume":
        cloud.volumes = []
    if event == "excess-access":
        cloud.secret[WEB]["DATABASE_URL"] = "wrong"
    if event == "runs":
        cloud.secret[WEB]["PAPER_RUN"] = "other"
    if event == "suspended":
        cloud.services[WORKER]["sleepApplication"] = True
    if event == "no-backup":
        cloud.backups = []
        cloud.execute = False
    with pytest.raises(Failure):
        provision(cloud, "w", "p", ZONE, verify=not cloud.execute)
    assert not cloud.actions


def test_cli_secrets_stay_off_argv_and_errors(monkeypatch):
    monkeypatch.setenv("RAILWAY_API_TOKEN", "stale-token")
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "sensitive")
    secret = "secret-placeholder-for-db"
    calls = []

    def fake(args, **kw):
        assert args[0:2] == ["railway", "api"] and args[-3:] == ["--variables", "@-", "--compact"]
        assert secret not in repr(args) and secret not in repr(kw["env"])
        assert "TELEGRAM_BOT_TOKEN" not in kw["env"] and "RAILWAY_API_TOKEN" not in kw["env"]
        calls.append(json.loads(kw["input"]))
        if len(calls) == 1:
            return subprocess.CompletedProcess(
                args, 0, json.dumps({"data": {"me": {"workspaces": []}}}), ""
            )
        return subprocess.CompletedProcess(
            args,
            1,
            json.dumps({"errors": [{"message": secret, "extensions": {"code": secret}}]}),
            secret,
        )

    monkeypatch.setattr(subprocess, "run", fake)
    with pytest.raises(Failure, match="Read-only"):
        RailwayCLI().call("set", input={})
    assert not calls
    assert RailwayCLI().call("account") == {"workspaces": []}
    with pytest.raises(Failure) as err:
        RailwayCLI(True).call("set", input={"variables": {"password": secret}})
    assert secret not in str(err.value)
    assert calls == [{}, {"input": {"variables": {"password": secret}}}]


def test_public_source_railway_hobby_placement_and_branch(capsys):
    cloud = deployed()
    cloud.execute = False
    cloud.workspace = dict(plan="HOBBY", preferredRegion=ZONE)
    cloud.access = False
    cloud.manual = True
    cloud.backups = []
    cloud.placement = {}
    for name, cfg in cloud.services.items():
        cfg.update(serviceName=name, region=None, numReplicas=None)
        if name != DB:
            cfg["latestDeployment"]["meta"] = dict(branch=BRANCH, commitHash="1" * 40)
        cloud.placement[name] = dict(deploy=dict(multiRegionConfig={ZONE: dict(numReplicas=1)}))
    acts = list(cloud.actions)
    provision(cloud, "w", "p", ZONE, verify=True)
    out = capsys.readouterr().out
    assert "Hobby" in out and "no automatic GitHub trigger" in out
    cloud.services[WEB]["latestDeployment"]["meta"]["branch"] = "main"
    with pytest.raises(Failure, match="running branch"):
        provision(cloud, "w", "p", ZONE, verify=True)
    cloud.services[WEB]["latestDeployment"]["meta"].clear()
    with pytest.raises(Failure, match="deployed branch"):
        provision(cloud, "w", "p", ZONE, verify=True)
    cloud.services[WEB]["latestDeployment"]["meta"].update(branch=BRANCH, commitHash="2" * 40)
    cloud.placement[WORKER]["deploy"]["multiRegionConfig"]["elsewhere"] = dict(numReplicas=1)
    with pytest.raises(Failure, match="exactly one region"):
        provision(cloud, "w", "p", ZONE, verify=True)
    assert cloud.actions == acts
