# Changelog

## [0.2.5](https://github.com/Tampipo/eigora-api/compare/v0.2.4...v0.2.5) (2026-12-23)


### Features

* add antenna array and crystal endpoints ([58d604d](https://github.com/Tampipo/eigora-api/commit/58d604d0be7a0d68923b48a337834a44212d54d1))
* add crossed plane waves and the error of the approximations ([5fa9426](https://github.com/Tampipo/eigora-api/commit/5fa9426f17b26a75201293e5cf65f171d249da1e))
* add polarisation, radiation and loop endpoints ([c1c6a17](https://github.com/Tampipo/eigora-api/commit/c1c6a17fdd62ab320316c7d7879a24ebc886b6c3))
* add the field behind slits ([4001e64](https://github.com/Tampipo/eigora-api/commit/4001e6423a80d75f841073a7368283d09de14ab1))
* plane waves up to an angle and spot width behind slits ([8a42697](https://github.com/Tampipo/eigora-api/commit/8a42697e6d129e28bd67d0c306394d8bd351fcea))


### Bug Fixes

* use eigora 0.1.3 ([518f1a9](https://github.com/Tampipo/eigora-api/commit/518f1a9b884364ebacd66d8a7aff0cb9aa3446e1))

## [0.2.4](https://github.com/Tampipo/eigora-api/compare/v0.2.3...v0.2.4) (2026-12-12)


### Bug Fixes

* make the Fermi temperature depend on spin ([cfecc5e](https://github.com/Tampipo/eigora-api/commit/cfecc5e03ceaa30a20c88dafc1999f91649322b5))
* pin eigora to v0.1.2 ([048700c](https://github.com/Tampipo/eigora-api/commit/048700cb5d7c36013362db90d5dd211de44b033d))

## [0.2.3](https://github.com/Tampipo/eigora-api/compare/v0.2.2...v0.2.3) (2026-11-01)


### Bug Fixes

* pin eigora to v0.1.1 ([5a528d4](https://github.com/Tampipo/eigora-api/commit/5a528d48b3589e688a2fe56bc727d1e71f7bf0bc))
* pin eigora to v0.1.1 ([015c2a1](https://github.com/Tampipo/eigora-api/commit/015c2a139cba65ca16b8b6b1a3cdc6349f378ce5))

## [0.2.2](https://github.com/Tampipo/eigora-api/compare/v0.2.1...v0.2.2) (2026-08-30)


### Features

* add statphys routes and schemas ([9fb6b49](https://github.com/Tampipo/eigora-api/commit/9fb6b49cba7666efd8e1ff3ee23904d2eb62bb20))
* add statphys routes and schemas ([429f276](https://github.com/Tampipo/eigora-api/commit/429f27621784b73e7c8eabd63aa2700401371ad9))

## [0.2.1](https://github.com/Tampipo/eigora-api/compare/v0.2.0...v0.2.1) (2026-08-18)


### Bug Fixes

* derive app version from package metadata instead of a hardcoded … ([517b0dc](https://github.com/Tampipo/eigora-api/commit/517b0dc6859e823ea5f77989c905c1e27e1f3fff))
* derive app version from package metadata instead of a hardcoded string ([f408b74](https://github.com/Tampipo/eigora-api/commit/f408b74044b8e596f8f9eecacb4e1195a13fde55))

## [0.2.0](https://github.com/Tampipo/eigora-api/compare/v0.1.0...v0.2.0) (2026-08-18)


### ⚠ BREAKING CHANGES

* all endpoints move from /qm/* to /v1/qm/*, including the /qm/evolve WebSocket. Existing callers (eigora-web) must update their base path accordingly.

### Features

* version API routes under /v1 ([ecd03b9](https://github.com/Tampipo/eigora-api/commit/ecd03b908381dafd6df1987202c641f023f604d2))

## [0.2.0](https://github.com/Tampipo/eigora-api/compare/eigora-api-v0.1.0...eigora-api-v0.2.0) (2026-08-18)


### ⚠ BREAKING CHANGES

* all endpoints move from /qm/* to /v1/qm/*, including the /qm/evolve WebSocket. Existing callers (eigora-web) must update their base path accordingly.

### Features

* version API routes under /v1 ([ecd03b9](https://github.com/Tampipo/eigora-api/commit/ecd03b908381dafd6df1987202c641f023f604d2))
