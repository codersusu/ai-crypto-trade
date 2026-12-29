"""Provision a single isolated paper-trading project. Default mode is read-only.

Run outside the application. This file and all platform credentials are excluded
from the Docker build. Never log the variable map, query variables or raw replies.
"""

import argparse
import os
import secrets

import httpx

API = "https://backboard.railway.com/graphql/v2"
REPO = "codersusu/ai-trade-lab"
BRANCH = "paper-trading"
PROJECT = "ai-trade-lab-paper"
DB, WORKER, WEB = "postgres", "worker", "dashboard"
MOUNT = "/var/lib/postgresql/data"
RUN = "r12-trial-01"
GQL = {
    "scope": """query { apiToken { workspaces { id name } } }""",
    "account": """query { me { workspaces { id } } }""",
    "workspace": """query($id:String!) { workspace(workspaceId:$id){id name} }""",
    "source": """query($repo:String!) { gitHubRepoAccessAvailable(fullRepoName:$repo){hasAccess isPublic} }""",
    "projects": """query($id:String!){projects(workspaceId:$id){edges{node{id name}}}}""",
    "create": """mutation($input:ProjectCreateInput!){projectCreate(input:$input){id name}}""",
    "info": """query($id:String!) {project(id:$id){id name primaryEnvironmentId description isPublic workspaceId prDeploys
              services{edges{node{id name}}} environments{edges{node{id name}}}}}""",
    "service": """mutation($input:ServiceCreateInput!){serviceCreate(input:$input){id name}}""",
    "instance": """query($env:String!, $sid:String!) {serviceInstance(environmentId:$env, serviceId:$sid){
                 serviceName region sleepApplication numReplicas cronSchedule source {repo image} latestDeployment {id status}
                 healthcheckPath watchPatterns }}""",
    "update": """mutation($env:String!, $sid:String!, $input:ServiceInstanceUpdateInput!){
               serviceInstanceUpdate(environmentId:$env,serviceId:$sid,input:$input)}""",
    "link": """mutation($id:String!, $input:ServiceConnectInput!) {serviceConnect(id:$id,input:$input){id}}""",
    "vars": """query($pid:String!, $env:String!, $sid:String!) {
                variables(projectId:$pid,environmentId:$env,serviceId:$sid,unrendered:true)}""",
    "set": """mutation($input:VariableCollectionUpsertInput!){variableCollectionUpsert(input:$input)}""",
    "volumes": """query($id:String!) { environment(id:$id){volumeInstances {edges {
                 node { id mountPath serviceId region }}}}}""",
    "volume": """mutation($input:VolumeCreateInput!){volumeCreate(input:$input){id}}""",
    "backups": """query($id:String!){volumeInstanceBackupScheduleList(volumeInstanceId:$id){kind}}""",
    "protect": """mutation($id:String!, $kinds:[VolumeInstanceBackupScheduleKind!]!) {
                  volumeInstanceBackupScheduleUpdate(volumeInstanceId:$id,kinds:$kinds)}""",
    "domains": """query($pid:String!, $env:String!, $sid:String!) {
                  domains(projectId:$pid,environmentId:$env,serviceId:$sid){serviceDomains{domain targetPort} customDomains{domain}}}""",
    "tcp": """query($env:String!, $sid:String!) { tcpProxies(environmentId:$env, serviceId:$sid){id}}""",
    "domain": """mutation($input:ServiceDomainCreateInput!){serviceDomainCreate(input:$input){domain}}""",
    "deploy": """mutation($env:String!, $sid:String!) {
                 serviceInstanceDeployV2(environmentId:$env,serviceId:$sid)}""",
    "triggers": """query($pid:String!, $env:String!, $sid:String!){
                   deploymentTriggers(projectId:$pid,environmentId:$env, serviceId:$sid){
                     edges{node{branch repository}}}}""",
    "regions": """query($pid:String!){regions(projectId:$pid){name region}}""",
}


class Failure(RuntimeError):
    pass


class Railway:
    def __init__(self, token, execute=False):
        if not token or any(x.isspace() for x in token):
            raise Failure("RAILWAY_API_TOKEN missing or malformed")
        self.token, self.execute = token, execute

    def call(self, operation, **variables):
        if not self.execute and GQL[operation].lstrip().startswith("mutation"):
            raise Failure("Read-only preflight")
        try:
            r = httpx.post(
                API,
                json={"query": GQL[operation], "variables": variables},
                headers={"Authorization": "Bearer " + self.token},
                timeout=40,
                follow_redirects=False,
            )
            reply = r.json()
        except (httpx.HTTPError, ValueError):
            raise Failure("Railway transport error in " + operation) from None
        if r.status_code != 200 or reply.get("errors") or not reply.get("data"):
            err = next(iter(reply.get("errors", [])), {})
            code = err.get("extensions", {}).get("code", "")
            where = "authorization" if "uthoriz" in err.get("message", "") else "API"
            raise Failure(f"Railway {where} failed at {operation} (HTTP {r.status_code}, {code[:40]})")
        v = next(iter(reply["data"].values()))
        if v is False or v is None:
            raise Failure("Unexpected empty reply at " + operation)
        return v


def nodes(connection):
    return [edge["node"] for edge in connection["edges"]]


def config(name, prior, origin):
    """No mutation of existing secrets. Database passwords are service references."""
    if name == DB:
        return dict(
            POSTGRES_USER="paper_owner",
            POSTGRES_DB="paper",
            POSTGRES_PASSWORD=prior.get("POSTGRES_PASSWORD") or secrets.token_urlsafe(34),
            PGDATA=MOUNT + "/pgdata",
            POSTGRES_INITDB_ARGS="--auth-host=scram-sha-256",
        )
    host = "${{postgres.RAILWAY_PRIVATE_DOMAIN}}:5432/paper"
    z = dict(
        PAPER_ROLE="worker" if name == WORKER else "web",
        PAPER_RUN=prior.get("PAPER_RUN") or RUN,
        DASHBOARD_ORIGIN=origin,
        PORT="8080",
    )
    if name == WORKER:
        z.update(
            DATABASE_URL="postgresql://paper_owner:${{postgres.POSTGRES_PASSWORD}}@" + host,
            DB_READER_PASSWORD=prior.get("DB_READER_PASSWORD") or secrets.token_urlsafe(34),
        )
        token, chat = (os.getenv(k, "") for k in ("TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID"))
        if token and chat and not (prior.get("TELEGRAM_BOT_TOKEN") or prior.get("TELEGRAM_CHAT_ID")):
            z.update(TELEGRAM_BOT_TOKEN=token, TELEGRAM_CHAT_ID=chat)
        if os.getenv("HEALTHCHECKS_URL") and not prior.get("HEALTHCHECKS_URL"):
            z.update(HEALTHCHECKS_URL=os.environ["HEALTHCHECKS_URL"])
    else:
        z.update(
            DASHBOARD_DATABASE_URL="postgresql://paper_dashboard:${{worker.DB_READER_PASSWORD}}@" + host,
            DASHBOARD_PASSWORD=prior.get("DASHBOARD_PASSWORD") or secrets.token_urlsafe(28),
        )
    return z


def settings(name, region):
    z = dict(
        sleepApplication=False,
        region=region,
        numReplicas=1,
        restartPolicyType="ON_FAILURE",
        restartPolicyMaxRetries=10,
    )
    if name != DB:
        common = [
            "/Dockerfile",
            "/.dockerignore",
            "/railway.json",
            "/paper/requirements.txt",
            "/paper/__init__.py",
            "/paper/__main__.py",
            "/paper/db.py",
        ]
        change = (
            ["/paper/static/**", "/paper/web.py"]
            if name == WEB
            else [
                "/paper/seed.json.gz",
                *[
                    "/paper/" + x + ".py"
                    for x in (
                        "worker",
                        "market",
                        "strategy",
                        "execution",
                        "ledger",
                        "alpha",
                        "engine",
                        "monitor",
                        "notify",
                    )
                ],
            ]
        )
        z.update(watchPatterns=common + change, healthcheckPath="/healthz", healthcheckTimeout=240)
    return z


def perimeter(q, pid, env, sid, name):
    """The dashboard is the sole public ingress. No raw TCP or custom domains."""
    public = q("domains", pid=pid, env=env, sid=sid)
    if q("tcp", env=env, sid=sid) or public["customDomains"]:
        raise Failure("Review TCP or custom domains on " + name)
    domains = public["serviceDomains"]
    if name != WEB and domains:
        raise Failure("Internal services cannot have public domains")
    if domains and (len(domains) != 1 or domains[0]["targetPort"] != 8080):
        raise Failure("Verify dashboard domain")
    return domains


def ensure_existing(name, old):
    """Fail before changing any existing database layout or account bindings."""
    if name == DB:
        if not old.get("POSTGRES_PASSWORD") or any(
            old.get(k) != v
            for k, v in (
                ("POSTGRES_USER", "paper_owner"),
                ("POSTGRES_DB", "paper"),
                ("PGDATA", MOUNT + "/pgdata"),
            )
        ):
            raise Failure("Verify existing database identity and storage")
    elif not old.get("PAPER_RUN") or not old.get(
        "DB_READER_PASSWORD" if name == WORKER else "DASHBOARD_PASSWORD"
    ):
        raise Failure("Verify existing run and credentials")
    forbidden = {"RAILWAY_API_TOKEN", "RAILWAY_TOKEN", "BINANCE_API_KEY", "BINANCE_API_SECRET"}
    if name == WEB:
        forbidden |= {"DATABASE_URL", "DB_READER_PASSWORD", "TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID"}
    if any(old.get(k) for k in forbidden):
        raise Failure("Unexpected privileged configuration on " + name)


def provision(api, workspace_id, pid, region, verify=False):
    q = api.call
    if not workspace_id and not pid:
        try:
            spaces = q("scope")["workspaces"]
        except Failure:
            spaces = q("account")["workspaces"]
        if len(spaces) != 1:
            raise Failure("Choose one Railway workspace with --workspace")
        workspace_id = spaces[0]["id"]
    if not pid:
        print("Workspace", q("workspace", id=workspace_id)["name"])
        matches = [p for p in nodes(q("projects", id=workspace_id)) if p["name"] == PROJECT]
        if len(matches) > 1:
            raise Failure("More than one matching project, specify --project")
        pid = matches[0]["id"] if matches else None
    access = q("source", repo=REPO)
    if not access["hasAccess"] and not access["isPublic"]:
        raise Failure("Connect the Railway GitHub app to " + REPO)
    if not pid:
        if verify:
            raise Failure("Paper project is not deployed")
        if not api.execute:
            print("Ready for a new private project", PROJECT)
            return
        pid = q(
            "create",
            input=dict(
                name=PROJECT,
                workspaceId=workspace_id,
                isPublic=False,
                prDeploys=False,
                description="AI Trade Lab / isolated paper simulation",
            ),
        )["id"]
    p = q("info", id=pid)
    if p["name"] != PROJECT:
        raise Failure("This deployer manages only " + PROJECT)
    if p["isPublic"] or p["prDeploys"] or (workspace_id and p["workspaceId"] != workspace_id):
        raise Failure("Verify project privacy, workspace and PR deployments")
    envs = nodes(p["environments"])
    if len(envs) != 1:
        raise Failure("Expected a single, dedicated environment")
    env = envs[0]["id"]
    ids = {x["name"]: x["id"] for x in nodes(p["services"])}
    if set(ids) - {DB, WEB, WORKER}:
        raise Failure("Existing unrelated services, refusing to change this project")
    print("Project https://railway.com/project/" + pid)
    connected = set()
    zones = set()
    current_runs = set()
    dashboard = None
    for name, sid in ids.items():
        domains = perimeter(q, pid, env, sid, name)
        if name == WEB and domains:
            dashboard = domains[0]["domain"]
        instance = q("instance", env=env, sid=sid)
        src = instance.get("source") or {}
        if src.get("repo") or src.get("image"):
            connected.add(name)
            zones.add(instance["region"])
            if (
                instance.get("cronSchedule")
                or instance.get("sleepApplication")
                or instance.get("numReplicas") != 1
            ):
                raise Failure("Expected one always-on replica per service")
            if name == DB and src.get("image") != "postgres:17-alpine":
                raise Failure("Different database image")
            if name != DB and src.get("repo") != REPO:
                raise Failure("Different application source")
            if name != DB:
                triggers = nodes(q("triggers", pid=pid, env=env, sid=sid))
                if not triggers or any(t["branch"] != BRANCH for t in triggers):
                    raise Failure("Verify deployment branch")
                if verify and instance["healthcheckPath"] != "/healthz":
                    raise Failure("Verify health probe")
            if api.execute or verify:
                old = q("vars", pid=pid, env=env, sid=sid)
                ensure_existing(name, old)
                if name != DB:
                    current_runs.add(old["PAPER_RUN"])
            if verify and (instance.get("latestDeployment") or {}).get("status") != "SUCCESS":
                raise Failure("Deployment not healthy for " + name)
        print(name, instance["region"], (instance.get("latestDeployment") or {}).get("status", "NEW"))
    if len(current_runs) > 1:
        raise Failure("Web and worker run IDs differ")
    if len(zones) > 1 or (region and zones and region not in zones):
        raise Failure("Verify service regions before applying changes")
    if DB in connected:
        storage = [
            v for v in nodes(q("volumes", id=env)["volumeInstances"]) if v["serviceId"] == ids[DB]
        ]
        if len(storage) != 1 or storage[0]["mountPath"] != MOUNT or storage[0]["region"] not in zones:
            raise Failure("Unexpected existing database volume")
        if verify:
            kinds = {b["kind"] for b in q("backups", id=storage[0]["id"])}
            if not {"DAILY", "WEEKLY"} <= kinds:
                raise Failure("Check daily and weekly backups")
    if verify:
        if not dashboard or connected != {DB, WORKER, WEB}:
            raise Failure("Not all services are connected")
        print("Service configuration and deployment status verified. Dashboard https://" + dashboard)
    if not api.execute:
        return
    if not region or region not in {a["region"] for a in q("regions", pid=pid)}:
        raise Failure("Choose a supported region using --region")
    for name in (DB, WORKER, WEB):
        if name not in ids:
            ids[name] = q("service", input=dict(projectId=pid, environmentId=env, name=name))["id"]

    def params(name):
        return dict(env=env, sid=ids[name])

    def vol():
        return [v for v in nodes(q("volumes", id=env)["volumeInstances"]) if v["serviceId"] == ids[DB]]

    volumes = vol()
    if not volumes:
        q(
            "volume",
            input=dict(
                projectId=pid, serviceId=ids[DB], environmentId=env, mountPath=MOUNT, region=region
            ),
        )
        volumes = vol()
    if len(volumes) != 1 or volumes[0]["mountPath"] != MOUNT or volumes[0]["region"] != region:
        raise Failure("Check persistent volume path and region before starting database")
    for name in (DB, WORKER, WEB):
        domains = perimeter(q, pid, env, ids[name], name)
    if not domains:
        domain = q("domain", input=dict(serviceId=ids[WEB], environmentId=env, targetPort=8080))[
            "domain"
        ]
    elif len(domains) == 1 and domains[0]["targetPort"] == 8080:
        domain = domains[0]["domain"]
    else:
        raise Failure("Verify dashboard domain")
    origin = "https://" + domain
    runs = set()
    for name in (DB, WORKER, WEB):
        current = q("instance", **params(name))
        src = current.get("source") or {}
        old = q("vars", pid=pid, **params(name))
        if name == DB and src.get("image") and not old.get("POSTGRES_PASSWORD"):
            raise Failure("Missing existing database credential")
        desired = config(name, old, origin)
        if name != DB:
            runs.add(desired["PAPER_RUN"])
        if len(runs) > 1:
            raise Failure("Web and worker run IDs differ")
        diff = {k: v for k, v in desired.items() if old.get(k) != v}
        if diff:
            q(
                "set",
                input=dict(
                    projectId=pid,
                    environmentId=env,
                    serviceId=ids[name],
                    variables=diff,
                    skipDeploys=True,
                    replace=False,
                ),
            )
        if not src.get("image") and not src.get("repo"):
            q("update", **params(name), input=settings(name, region))
            source = {"image": "postgres:17-alpine"} if name == DB else {"repo": REPO, "branch": BRANCH}
            q("link", id=ids[name], input=source)
            print("Connected", name)
        elif diff:
            q("deploy", **params(name))
            print("Updated", name)
    vid = volumes[0]["id"]
    kinds = {b["kind"] for b in q("backups", id=vid)}
    if "DAILY" not in kinds or "WEEKLY" not in kinds:
        q("protect", id=vid, kinds=sorted(kinds | {"DAILY", "WEEKLY"}))
    print("Check deployment health and backups in Railway. Dashboard:", origin)


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--apply", action="store_true", help="Provision billed Railway resources")
    mode.add_argument("--verify", action="store_true", help="Read-only deployment and backup checks")
    parser.add_argument("--workspace", default=os.getenv("RAILWAY_WORKSPACE_ID"))
    parser.add_argument("--project", default=os.getenv("RAILWAY_PROJECT_ID"))
    parser.add_argument("--region", default=os.getenv("RAILWAY_REGION"))
    args = parser.parse_args()
    if args.apply and not args.region:
        parser.error("--apply requires --region")
    try:
        api = Railway(os.getenv("RAILWAY_API_TOKEN", "").strip(), args.apply)
        provision(api, args.workspace, args.project, args.region, args.verify)
    except Failure as err:
        raise SystemExit(str(err)) from None


if __name__ == "__main__":
    main()
