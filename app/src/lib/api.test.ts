import { http, HttpResponse } from "msw";
import { describe, expect, it } from "vitest";
import { server } from "@/test/setup";
import { ApiError, apiUrl, getSession, initToken, listFiles, openProject, predict, setToken } from "./api";

describe("token", () => {
  it("is read from ?token= once, kept in sessionStorage and stripped from the address bar", () => {
    setToken(null);
    window.history.replaceState(null, "", "/?token=abc123&x=1#top");
    expect(initToken()).toBe("abc123");
    expect(sessionStorage.getItem("zephyr.token")).toBe("abc123");
    expect(window.location.search).toBe("?x=1");
    expect(window.location.hash).toBe("#top");
    window.history.replaceState(null, "", "/");
    expect(initToken()).toBe("abc123");
  });

  it("is sent as a bearer header", async () => {
    let auth: string | null = null;
    server.use(
      http.get("*/api/session", ({ request }) => {
        auth = request.headers.get("authorization");
        return HttpResponse.json({});
      }),
    );
    setToken("secret");
    await getSession();
    expect(auth).toBe("Bearer secret");
  });

  it("goes in the query of URLs for images and event streams", () => {
    setToken("t/1");
    expect(apiUrl("/measure/sets/a/frames/k.png")).toBe("/api/measure/sets/a/frames/k.png?token=t%2F1");
  });

  it("a wrong token is a 401 ApiError", async () => {
    setToken("wrong");
    await expect(getSession()).rejects.toMatchObject({ status: 401 });
  });
});

describe("errors", () => {
  it("maps a 409 body to ApiError.reason and keeps the body", async () => {
    server.use(
      http.post("*/api/measure/sets/:name/predict", () =>
        HttpResponse.json(
          { detail: "Keeping frames needs space", reason: "cache_space", need_bytes: 1200, free_bytes: 900 },
          { status: 409 },
        ),
      ),
    );
    const e = await predict("s1").catch((x: unknown) => x);
    expect(e).toBeInstanceOf(ApiError);
    const err = e as ApiError;
    expect(err.status).toBe(409);
    expect(err.reason).toBe("cache_space");
    expect(err.detail).toBe("Keeping frames needs space");
    expect(err.body.need_bytes).toBe(1200);
  });

  it("a non-JSON error still gives a detail", async () => {
    server.use(http.get("*/api/files", () => new HttpResponse("boom", { status: 500 })));
    await expect(listFiles("/x")).rejects.toMatchObject({ status: 500, detail: "boom", reason: undefined });
  });

  it("the mock answers not_a_project, then creates with create: true", async () => {
    const e = await openProject("/home/ana/projects/new-study").catch((x: unknown) => x);
    expect((e as ApiError).reason).toBe("not_a_project");
    const project = await openProject("/home/ana/projects/new-study", true);
    expect(project.name).toBe("new-study");
  });

  it("refuses relative paths and ..", async () => {
    await expect(listFiles("../x")).rejects.toMatchObject({ status: 400 });
    await expect(listFiles("/home/../x")).rejects.toMatchObject({ status: 400 });
  });
});
